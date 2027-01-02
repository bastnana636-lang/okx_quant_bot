"""``nabot`` CLI entrypoint — pure-Python start, stop, status, logs, balance, history, validate, doctor, setup."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import defaultdict
from decimal import Decimal
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer
from tabulate import tabulate

from nabot import __version__, root_path
from nabot.config.secrets import (
    ETHKeyFileSecretManger,
    load_okx_credentials,
    okx_connector_config_path,
    password_verification_path,
    validate_password,
)
from nabot.config.settings import load_bot_config
from nabot.okx import constants as C
from nabot.okx.client import OKXPerpClient
from nabot.runtime import state as bot
from nabot.runtime.alerts import AlertDispatcher, load_compose_env_defaults
from nabot.runtime.engine import DRAWDOWN_STATE_KEY, TradingEngine, read_password_from_credential_dir
from nabot.runtime.logging_setup import init_logging, rotate_child_log_if_needed
from nabot.storage.db import LedgerDB


class ExitCode(IntEnum):
    OK = 0
    ERROR = 1
    NOT_FOUND = 2
    NOT_RUNNING = 3
    AUTH_ERROR = 4
    DEGRADED = 5


SNAPSHOT_STALE_S = 15.0
WS_STALE_S = 60.0
CANDLE_STALE_S = 600.0


app = typer.Typer(
    name="nabot",
    no_args_is_help=True,
    add_completion=False,
    help="Nabot — Lightweight pure-Python OKX perpetual trading engine.",
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _resolve_password() -> str:
    pw = read_password_from_credential_dir()
    if pw:
        return pw
    pw = os.environ.get("HBOT_PASSWORD") or os.environ.get("CONFIG_PASSWORD") or ""
    if pw:
        return pw
    env_file = root_path() / ".compose.env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("HBOT_PASSWORD="):
                return s.split("=", 1)[1].strip()
    return ""


def _snapshot_health_issues(snap: Optional[Dict[str, Any]], now: Optional[float] = None) -> List[str]:
    """Return human-readable health issues for a running engine snapshot."""
    if not snap:
        return ["missing status snapshot"]
    ts_now = time.time() if now is None else now
    issues: List[str] = []
    updated_at = float(snap.get("updated_at") or 0.0)
    age = max(0.0, ts_now - updated_at) if updated_at > 0 else float("inf")
    if age > SNAPSHOT_STALE_S:
        issues.append(f"snapshot stale ({age:.1f}s > {SNAPSHOT_STALE_S:.0f}s)")
    health = snap.get("health") or {}
    ws_map = health.get("ws") or {}
    for ws_name, info in ws_map.items():
        if not isinstance(info, dict):
            continue
        if not info.get("connected"):
            issues.append(f"ws:{ws_name} disconnected")
        elif info.get("last_recv_age_s") is not None and float(info["last_recv_age_s"]) > WS_STALE_S:
            issues.append(f"ws:{ws_name} silent {info['last_recv_age_s']}s")
    if health.get("reconcile_ok") is False:
        issues.append(f"reconcile failing ({health.get('last_reconcile_error') or 'unknown'})")
    candles_age = health.get("candles_max_age_s")
    if candles_age is not None and float(candles_age) > CANDLE_STALE_S:
        issues.append(f"candles stale ({float(candles_age):.0f}s > {CANDLE_STALE_S:.0f}s)")
    if health.get("drawdown_halted"):
        issues.append("drawdown halted")
    sl_guards = health.get("sl_guards")
    if isinstance(sl_guards, dict):
        total_g = int(sl_guards.get("total") or 0)
        guarded_g = int(sl_guards.get("guarded") or 0)
        if total_g > 0 and guarded_g < total_g:
            issues.append(f"sl_guards unprotected ({guarded_g}/{total_g})")
    v31 = snap.get("v31_portfolio")
    if isinstance(v31, dict) and v31.get("enabled") and v31.get("wide_ready") is False:
        uptime_s = float(health.get("uptime_s") or 0.0)
        if uptime_s > 300.0:
            issues.append(f"wide_feed not ready after {int(uptime_s)}s")
    return issues


def _request_fresh_snapshot(timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    """Ask the running engine for a fresh status.json via SIGUSR1 (or wait for periodic timer on Windows)."""
    pid = bot.read_pid()
    if pid is None or not bot.is_engine_pid(pid):
        return bot.read_status()
    prev_ts = (bot.read_status() or {}).get("updated_at", 0.0)
    if hasattr(signal, "SIGUSR1"):
        try:
            os.kill(pid, signal.SIGUSR1)
        except OSError:
            pass
    deadline = time.monotonic() + max(0.2, timeout)
    while time.monotonic() < deadline:
        snap = bot.read_status()
        if snap and snap.get("pid") == pid and snap.get("updated_at", 0.0) > prev_ts:
            return snap
        time.sleep(0.1)
    return bot.read_status()


def _force_kill_pid(pid: int) -> None:
    """Cross-platform hard kill (avoids AttributeError on Windows where SIGKILL does not exist)."""
    try:
        import psutil

        psutil.Process(pid).kill()
        return
    except Exception:
        pass
    sigkill = getattr(signal, "SIGKILL", None)
    if sigkill is not None:
        try:
            os.kill(pid, sigkill)
        except OSError:
            pass


def _stop_running_engine(timeout: float = 30.0) -> int:
    pid = bot.read_pid()
    if pid is None:
        bot.clear_stop_request()
        return ExitCode.NOT_RUNNING
    if not bot.is_engine_pid(pid):
        bot.clear_pid()
        bot.clear_stop_request()
        return ExitCode.NOT_RUNNING

    # Write cross-platform stop sentinel first so Windows engines shut down gracefully.
    try:
        bot.request_stop_file(pid)
    except OSError:
        pass
    if os.name != "nt":
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            bot.clear_pid()
            bot.clear_stop_request()
            return ExitCode.NOT_RUNNING

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not bot.is_engine_pid(pid):
            bot.clear_pid()
            bot.clear_stop_request()
            return ExitCode.OK
        time.sleep(0.2)

    # Escalate if stuck
    _force_kill_pid(pid)
    bot.clear_pid()
    bot.clear_stop_request()
    return ExitCode.OK


@app.callback(invoke_without_command=True)
def _root(
    version: Optional[bool] = typer.Option(None, "--version", is_eager=True, help="Show nabot version and exit."),
) -> None:
    if version:
        typer.echo(f"nabot {__version__}")
        raise typer.Exit(ExitCode.OK)


@app.command("start")
def start(
    config: str = typer.Argument("conf_okx_multi.yml", help="Bot config YAML in conf/scripts/."),
    v2_script: bool = typer.Option(False, "--v2-script", help="Accepted for backward compatibility."),
    replace: bool = typer.Option(False, "--replace", help="Stop any running bot before starting."),
    demo: bool = typer.Option(False, "--demo", help="Run against OKX simulated trading (x-simulated-trading: 1)."),
    wait: float = typer.Option(20.0, "--wait", help="Seconds to wait for initial engine snapshot."),
) -> None:
    """Start the detached nabot trading engine."""
    del v2_script  # Pure-Python engine always runs multi-pair strategy directly
    try:
        bot_cfg = load_bot_config(config)
    except Exception as exc:
        typer.echo(f"Invalid configuration: {exc}", err=True)
        raise typer.Exit(ExitCode.ERROR)

    password = _resolve_password()
    if not password:
        typer.echo("HBOT_PASSWORD is not set. Run `nabot setup` first.", err=True)
        raise typer.Exit(ExitCode.AUTH_ERROR)
    if password_verification_path().is_file() and not validate_password(ETHKeyFileSecretManger(password)):
        typer.echo("Invalid keystore password.", err=True)
        raise typer.Exit(ExitCode.AUTH_ERROR)

    if bot.running():
        if not replace:
            typer.echo(f"Bot is already running (pid={bot.read_pid()}). Use --replace to restart.", err=True)
            raise typer.Exit(ExitCode.ERROR)
        _stop_running_engine()

    bot.bot_dir().mkdir(parents=True, exist_ok=True)
    log_path = bot.log_file()
    rotate_child_log_if_needed(log_path)
    started_at = time.time()
    bot.write_meta(
        {
            "name": bot_cfg.name,
            "file": bot_cfg.config_file_name,
            "type": "nabot",
            "started_at": started_at,
            "demo": demo,
        }
    )
    bot.write_loaded(bot_cfg.config_file_name, "nabot")

    cmd = [
        sys.executable,
        "-m",
        "nabot.runtime.engine",
        "--name",
        bot_cfg.name,
        "--config",
        bot_cfg.config_file_name,
        "--password-stdin",
    ]
    if demo:
        cmd.append("--demo")

    env = dict(os.environ)
    env.pop("HBOT_PASSWORD", None)
    env.pop("CONFIG_PASSWORD", None)
    env["OKX_TRADER_ROOT"] = str(root_path())
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root_path()}{os.pathsep}{existing_pp}" if existing_pp else str(root_path())

    popen_kwargs: Dict[str, Any] = {
        "cwd": str(root_path()),
        "env": env,
        "stdin": subprocess.PIPE,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    else:
        popen_kwargs["start_new_session"] = True

    with open(log_path, "ab") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=log_fh, **popen_kwargs)
    if proc.stdin is not None:
        try:
            proc.stdin.write((password + "\n").encode("utf-8"))
            proc.stdin.flush()
        finally:
            proc.stdin.close()

    bot.write_pid(proc.pid)

    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(bot.tail_lines(log_path, 30))
            typer.echo(f"Engine exited prematurely (code={proc.returncode}):\n{tail}", err=True)
            bot.clear_pid()
            raise typer.Exit(ExitCode.AUTH_ERROR if proc.returncode == 4 else ExitCode.ERROR)
        snap = bot.read_status()
        if snap and snap.get("pid") == proc.pid and snap.get("running") and snap.get("updated_at", 0) >= started_at:
            typer.echo(f"Started nabot ({bot_cfg.name}, pid={proc.pid}, pairs={len(bot_cfg.pairs)}, demo={demo}).")
            raise typer.Exit(ExitCode.OK)
        time.sleep(0.25)

    typer.echo(f"Started nabot (pid={proc.pid}); still initializing (check `nabot status` / `nabot logs`).")


@app.command("run")
def run_foreground(
    config: str = typer.Argument("conf_okx_multi.yml", help="Bot config YAML in conf/scripts/."),
    demo: bool = typer.Option(False, "--demo", help="Run against OKX simulated trading (x-simulated-trading: 1)."),
    replace: bool = typer.Option(False, "--replace", help="Stop any running bot before starting."),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level (DEBUG, INFO, WARNING, ERROR)."),
) -> None:
    """Run the trading engine in the foreground (designed for systemd / supervisord)."""
    try:
        bot_cfg = load_bot_config(config)
    except Exception as exc:
        typer.echo(f"Invalid configuration: {exc}", err=True)
        raise typer.Exit(ExitCode.ERROR)

    password = _resolve_password()
    os.environ.pop("HBOT_PASSWORD", None)
    os.environ.pop("CONFIG_PASSWORD", None)
    if not password:
        typer.echo(
            "Keystore password not found (set CREDENTIALS_DIRECTORY/hbot_password, HBOT_PASSWORD, or run `nabot setup`).",
            err=True,
        )
        raise typer.Exit(ExitCode.AUTH_ERROR)
    if password_verification_path().is_file() and not validate_password(ETHKeyFileSecretManger(password)):
        typer.echo("Invalid keystore password.", err=True)
        raise typer.Exit(ExitCode.AUTH_ERROR)

    if bot.running(exclude_self=True):
        if not replace:
            typer.echo(f"Bot is already running (pid={bot.read_pid()}). Use --replace to restart.", err=True)
            raise typer.Exit(ExitCode.ERROR)
        _stop_running_engine()

    bot.bot_dir().mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    bot.write_meta(
        {
            "name": bot_cfg.name,
            "file": bot_cfg.config_file_name,
            "type": "nabot",
            "started_at": started_at,
            "demo": demo,
        }
    )
    bot.write_loaded(bot_cfg.config_file_name, "nabot")
    bot.write_pid(os.getpid())

    init_logging(bot_name=bot_cfg.name, level=log_level, silence_console=False)
    load_compose_env_defaults()
    try:
        engine = TradingEngine(bot_cfg, password=password, demo=bool(demo or os.environ.get("OKX_DEMO") == "1"))
        rc = asyncio.run(engine.run_forever())
    except ValueError as exc:
        bot.clear_pid()
        if "Invalid keystore password" in str(exc):
            typer.echo(str(exc), err=True)
            raise typer.Exit(ExitCode.AUTH_ERROR)
        raise typer.Exit(ExitCode.ERROR)
    except Exception:
        bot.clear_pid()
        raise typer.Exit(ExitCode.ERROR)
    raise typer.Exit(rc)


@app.command("stop")
def stop(
    timeout: float = typer.Option(30.0, "--timeout", help="Graceful stop timeout in seconds."),
) -> None:
    """Stop the running nabot engine gracefully."""
    rc = _stop_running_engine(timeout=timeout)
    if rc == ExitCode.NOT_RUNNING:
        typer.echo("nabot is not running.")
        raise typer.Exit(ExitCode.NOT_RUNNING)
    typer.echo("nabot stopped.")


from nabot.cli.status_render import ERROR_SCAN_LINES, Palette, render_structured_status


def _recent_log_errors() -> Dict[str, Any]:
    """Scan the tail of the structured log for ERROR/CRITICAL events."""
    lines = bot.tail_lines(bot.structured_log_file(), ERROR_SCAN_LINES)
    errs = [ln for ln in lines if " - ERROR - " in ln or " - CRITICAL - " in ln]
    messages = [ln.split(" - ", 4)[-1][:200] for ln in errs[-3:]]
    return {"count": len(errs), "messages": messages, "window": ERROR_SCAN_LINES}


@app.command("status")
def status(
    as_json: bool = typer.Option(False, "--json", help="Emit raw JSON snapshot."),
    raw: bool = typer.Option(False, "--raw", help="Print raw strategy format_status text instead of terminal tables."),
    plain: bool = typer.Option(False, "--plain", help="Disable ANSI colors in terminal output."),
) -> None:
    """Show current bot status, health, balances, open positions, and controller matrix."""
    running = bot.running()
    snap = _request_fresh_snapshot(timeout=3.0) if running else bot.read_status()
    issues = _snapshot_health_issues(snap) if running else []
    errors = _recent_log_errors() if running else {"count": 0, "messages": [], "window": ERROR_SCAN_LINES}
    if as_json:
        out = dict(snap or {"running": running})
        if running:
            out["health_issues"] = issues
            out["errors"] = errors
        typer.echo(json.dumps(out, indent=2, default=str))
        if not running:
            raise typer.Exit(ExitCode.NOT_RUNNING)
        raise typer.Exit(ExitCode.DEGRADED if issues else ExitCode.OK)

    if not running:
        typer.echo("nabot status: STOPPED")
        if snap and snap.get("updated_at"):
            typer.echo(f"Last snapshot: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(snap['updated_at']))}")
        raise typer.Exit(ExitCode.NOT_RUNNING)

    assert snap is not None
    if raw:
        text = snap.get("format_status") or ""
        typer.echo(text)
        if issues:
            raise typer.Exit(ExitCode.DEGRADED)
        return

    use_color = (not plain) and (os.environ.get("NO_COLOR") is None)
    rendered = render_structured_status(
        snapshot=snap,
        meta=bot.read_meta(),
        issues=issues,
        errors=errors,
        pal=Palette(enabled=use_color),
    )
    typer.echo(rendered, color=use_color)
    if issues:
        raise typer.Exit(ExitCode.DEGRADED)


@app.command("logs")
def logs(
    follow: bool = typer.Option(False, "-f", "--follow", help="Stream log lines continuously."),
    lines: int = typer.Option(100, "-n", "--lines", help="Number of trailing lines to show."),
) -> None:
    """View structured bot logs."""
    log_path = bot.structured_log_file()
    if not log_path.exists():
        fallback = bot.log_file()
        if not fallback.exists():
            typer.echo("No log file found.", err=True)
            raise typer.Exit(ExitCode.NOT_FOUND)
        log_path = fallback

    for line in bot.tail_lines(log_path, lines):
        typer.echo(line)

    if not follow:
        return
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(0, os.SEEK_END)
            while True:
                line = fh.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                else:
                    time.sleep(0.25)
    except KeyboardInterrupt:
        return


@app.command("balance")
def balance(
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    demo: bool = typer.Option(False, "--demo", help="Query OKX simulated trading account."),
) -> None:
    """Fetch live OKX USDT/USDC balances."""
    password = _resolve_password()
    if not password:
        typer.echo("HBOT_PASSWORD is not set.", err=True)
        raise typer.Exit(ExitCode.AUTH_ERROR)

    async def _fetch() -> Dict[str, float]:
        creds = load_okx_credentials(password)
        client = OKXPerpClient(
            api_key=creds.api_key,
            secret_key=creds.secret_key,
            passphrase=creds.passphrase,
            trading_pairs=[],
            domain=C.DEMO_DOMAIN if demo else C.DEFAULT_DOMAIN,
        )
        try:
            bals = await client.fetch_balances()
            return {k: float(v) for k, v in bals.items()}
        finally:
            await client.stop()

    bals = asyncio.run(_fetch())
    if as_json:
        typer.echo(json.dumps(bals, indent=2))
        return
    rows = [[asset, f"{amt:.4f}"] for asset, amt in sorted(bals.items())]
    typer.echo(tabulate(rows, headers=["Asset", "Total Equity"], tablefmt="github") if rows else "No balances.")


@app.command("history")
def history(
    name: Optional[str] = typer.Argument(None, help="Bot DB name (default: current bot)."),
    days: Optional[float] = typer.Option(None, "--days", help="Limit to last N days."),
) -> None:
    """Summarize recorded fills, volume, and fees from SQLite ledger."""
    db_file = bot.db_path_for(name) if name else bot.resolve_db_path()
    if not db_file or not Path(db_file).is_file():
        typer.echo("No trade database found.", err=True)
        raise typer.Exit(ExitCode.NOT_FOUND)

    db = LedgerDB(db_path=db_file)
    try:
        fills = db.get_trades(days=days)
    finally:
        db.close()

    if not fills:
        typer.echo("No trades found.")
        return

    grouped: Dict[str, List[Any]] = defaultdict(list)
    for f in fills:
        grouped[f.symbol].append(f)

    rows = []
    for pair, items in sorted(grouped.items()):
        buys = sum(1 for x in items if x.trade_type.upper() == "BUY")
        sells = sum(1 for x in items if x.trade_type.upper() == "SELL")
        base_vol = sum(Decimal(str(x.amount)) for x in items)
        quote_vol = sum(Decimal(str(x.amount)) * Decimal(str(x.price)) for x in items)
        fees = sum(Decimal(str(x.trade_fee_in_quote or 0)) for x in items)
        rows.append([pair, len(items), buys, sells, f"{base_vol:.4f}", f"{quote_vol:.2f}", f"{fees:.4f}"])

    typer.echo(tabulate(rows, headers=["Pair", "Trades", "Buys", "Sells", "Base Vol", "Quote Vol", "Fees (USDT)"], tablefmt="github"))


@app.command("smoke-v31")
def smoke_v31(
    config: str = typer.Option("conf_okx_multi.yml", "--config", help="Bot config YAML to smoke-test."),
    demo: bool = typer.Option(False, "--demo", help="Use OKX demo environment."),
    sample_coins: int = typer.Option(0, "--sample-coins", help="Limit 1H candle preload to N pairs (0 = all live)."),
) -> None:
    """Strictly read-only live OKX smoke test for V3.1_VT35_Fixed (ZERO orders, ZERO mode/lev changes)."""
    from nabot.execution.virtual_router import V31PortfolioRouter
    from nabot.market.store import MarketDataStore
    from nabot.market.wide_feed import Wide1HDataFeed

    cfg = load_bot_config(config)
    v31_cfg = cfg.portfolio_v31
    if v31_cfg is None or not v31_cfg.enabled:
        typer.echo("portfolio_v31 is not enabled in config.", err=True)
        raise typer.Exit(ExitCode.ERROR)

    password = _resolve_password()
    if not password:
        typer.echo("HBOT_PASSWORD is not set; cannot unlock keystore.", err=True)
        raise typer.Exit(ExitCode.AUTH_ERROR)

    async def _run_smoke() -> Dict[str, Any]:
        creds = load_okx_credentials(password)
        client = OKXPerpClient(
            api_key=creds.api_key,
            secret_key=creds.secret_key,
            passphrase=creds.passphrase,
            trading_pairs=cfg.trading_pairs,
            domain=C.DEMO_DOMAIN if demo else C.DEFAULT_DOMAIN,
        )
        try:
            await client.sync_server_time(force=True)
            acct_lv = await client.get_account_level()
            swap_rules = await client.load_trading_rules()
            spot_rules = await client.load_spot_trading_rules()
            bals = await client.fetch_balances(include_all_ccys=True)
            positions = await client.fetch_positions()

            wide_live = [p for p in v31_cfg.wide_universe if p in swap_rules]
            wide_spot_live = [p for p in wide_live if p in spot_rules]
            wide_missing = sorted(set(v31_cfg.wide_universe) - set(wide_live))
            preload_list = wide_live[:sample_coins] if sample_coins > 0 else wide_live

            store = MarketDataStore(client, [])
            feed = Wide1HDataFeed(client, wide_live)
            router = V31PortfolioRouter(v31_cfg, client, store, feed)
            router.account_level = acct_lv
            router.carry_active = bool(v31_cfg.carry_enabled and acct_lv is not None and acct_lv >= C.ACCT_LV_MULTI_CCY and spot_rules)

            loaded_n = await feed.preload(pairs_override=preload_list, concurrency=4, include_spot_tickers=router.carry_active)
            now_s = time.time()
            updated = router.update_overlays(now_s)
            eq_usd = client.get_total_equity_usd()
            t_swap, t_spot = router.compute_scaled_targets(now_s, eq_usd)
            summary = router.get_status_summary()

            return {
                "ok": True,
                "read_only": True,
                "demo": demo,
                "version": v31_cfg.version,
                "server_time_offset_s": round(client.auth.time_offset_s, 3),
                "account_level": acct_lv,
                "carry_active": router.carry_active,
                "total_equity_usd": round(float(eq_usd), 2),
                "nonzero_balance_ccys": sorted(k for k, v in bals.items() if v != 0),
                "open_swap_positions": len(positions),
                "wide_universe_requested": len(v31_cfg.wide_universe),
                "wide_universe_swap_live": len(wide_live),
                "wide_universe_spot_live": len(wide_spot_live),
                "wide_universe_missing": wide_missing,
                "preloaded_pairs_requested": len(preload_list),
                "preloaded_pairs_ok": loaded_n,
                "feed_ready": feed.ready,
                "overlays_updated": updated,
                "dry_target_swap_count": len(t_swap),
                "dry_target_spot_count": len(t_spot),
                "vol_target": summary["vol_target"],
                "xsec_legs": summary["xsec_legs"],
                "tsmom_legs": summary["tsmom_legs"],
                "carry_pairs": summary["carry_pairs"],
            }
        finally:
            await client.stop()

    report = asyncio.run(_run_smoke())
    typer.echo(json.dumps(report, indent=2))


@app.command("validate")
def validate(
    config: str = typer.Option("conf_okx_multi.yml", "--config", help="Bot config YAML to validate."),
) -> None:
    """Validate all pair configurations and barrier schemas without placing orders."""
    cfg = load_bot_config(config)
    for p in cfg.pairs:
        typer.echo(
            f"{p.trading_pair}: mode={p.signal_mode}; lev={p.leverage}x; "
            f"cap={p.total_amount_quote} USDT; risk_frac={p.risk_frac}; "
            f"tp={p.swing_tp_pct}; trail={p.swing_trail_mode}; tp1={p.tp1_pct}@{p.tp1_frac}"
        )
    typer.echo(f"Validated {len(cfg.pairs)} pair configs ({cfg.config_file_name}). No exchange orders submitted.")
    if cfg.portfolio_v31 is not None and cfg.portfolio_v31.enabled:
        v = cfg.portfolio_v31
        typer.echo(
            f"Portfolio V3.1: version={v.version}; virtual_books={v.virtual_books}; "
            f"weights=(core={v.core_weight}, xsec_total={v.total_xsec_weight:.2f} "
            f"[adr={v.xsec_4tr_weight}, struct={v.xsec_struct_weight}, pcarry={v.xsec_perp_carry_weight}, crowd={v.xsec_crowd_weight}], "
            f"carry={v.carry_weight}, tsmom_lo={v.tsmom_lo_weight}); "
            f"vt_mode={v.vol_target_mode}; target_vol={v.target_vol}; max_vol_scale={v.max_vol_scale}; max_gross_lev={v.max_gross_lev}x; "
            f"wide_universe={len(v.wide_universe)} pairs; carry_enabled={v.carry_enabled}; crowd_enabled={v.crowd_enabled}"
        )


@app.command("doctor")
def doctor(
    config: str = typer.Option("conf_okx_multi.yml", "--config"),
) -> None:
    """Diagnose local configuration, keystore, permissions, risk guards, alerts, and bot runtime state."""
    checks: List[List[str]] = []
    cfg = None
    try:
        cfg = load_bot_config(config)
        checks.append(["Config", "OK", f"{cfg.config_file_name} ({len(cfg.pairs)} pairs)"])
    except Exception as exc:
        checks.append(["Config", "FAIL", str(exc)])

    if cfg is not None:
        if cfg.max_global_drawdown_quote or cfg.max_controller_drawdown_quote:
            checks.append(
                [
                    "Drawdown limits",
                    "OK",
                    f"global={cfg.max_global_drawdown_quote} ctrl={cfg.max_controller_drawdown_quote}",
                ]
            )
        else:
            checks.append(["Drawdown limits", "WARN", "max_global_drawdown_quote / max_controller_drawdown_quote not set"])
        if cfg.disaster_stop_multiplier > 0:
            checks.append(["Disaster stop", "OK", f"exchange algo SL @ {cfg.disaster_stop_multiplier}x strategy SL"])
        else:
            checks.append(["Disaster stop", "WARN", "disabled (disaster_stop_multiplier=0)"])
        if cfg.portfolio_v31 is not None and cfg.portfolio_v31.enabled:
            v = cfg.portfolio_v31
            checks.append([
                "Portfolio V3.1",
                "OK",
                f"{v.version} xsec={v.total_xsec_weight:.2f}x vt_mode={v.vol_target_mode} vt={v.target_vol} max_sc={v.max_vol_scale} cap={v.max_gross_lev}x wide={len(v.wide_universe)} carry={v.carry_enabled} crowd={v.crowd_enabled}",
            ])

    pv = password_verification_path()
    conn = okx_connector_config_path()
    checks.append(["Keystore verification", "OK" if pv.is_file() else "MISSING", str(pv)])
    checks.append(["Encrypted OKX keys", "OK" if conn.is_file() else "MISSING", str(conn)])

    if os.name != "nt":
        loose = []
        for p in (pv, conn, root_path() / ".compose.env"):
            if p.is_file():
                mode = p.stat().st_mode & 0o777
                if mode & 0o077:
                    loose.append(f"{p.name}({oct(mode)})")
        if loose:
            checks.append(["Secret permissions", "WARN", f"too permissive: {', '.join(loose)} (run chmod 600)"])
        else:
            checks.append(["Secret permissions", "OK", "600 (owner-only)"])

    pw = _resolve_password()
    if pw and pv.is_file():
        ok = validate_password(ETHKeyFileSecretManger(pw))
        checks.append(["Keystore unlock", "OK" if ok else "FAIL", "password verified" if ok else "wrong password"])
    else:
        checks.append(["Keystore unlock", "WARN", "password not loaded in env/credentials"])

    load_compose_env_defaults()
    alerter = AlertDispatcher(bot_name=cfg.name if cfg else "nabot")
    if alerter.enabled:
        alert_status = "WARN" if alerter.telegram_partial else "OK"
        alert_detail = alerter.describe_channels()
    elif alerter.telegram_partial:
        alert_status = "WARN"
        alert_detail = alerter.describe_channels()
    else:
        alert_status = "INFO"
        alert_detail = "no webhook/telegram set (run `nabot setup --telegram`)"
    checks.append(["Alerts", alert_status, alert_detail])

    # Writability check (catches Docker root:root ownership trap when switching to systemd user)
    write_targets = [
        root_path() / "data",
        root_path() / "data" / "bot",
        root_path() / "logs",
    ]
    if cfg is not None:
        write_targets.append(root_path() / "data" / f"{cfg.name}.sqlite")
    write_targets.append(root_path() / "data" / "bot" / "equity_curve_state.json")
    unwritable = []
    for target in write_targets:
        if target.exists() and not os.access(target, os.W_OK):
            unwritable.append(str(target))
    if unwritable:
        checks.append(["Data writability", "FAIL", f"not writable by uid={os.getuid()}: {', '.join(unwritable)}"])
    else:
        checks.append(["Data writability", "OK", f"writable by uid={os.getuid()}"])

    # Disk space check on data directory
    disk_probe = root_path() / "data"
    if not disk_probe.exists():
        disk_probe = root_path()
    try:
        free_mb = shutil.disk_usage(disk_probe).free / (1024 * 1024)
        if free_mb < 150:
            checks.append(["Disk space", "FAIL", f"{free_mb:.0f} MB free (< 150 MB)"])
        elif free_mb < 500:
            checks.append(["Disk space", "WARN", f"{free_mb:.0f} MB free (< 500 MB)"])
        else:
            checks.append(["Disk space", "OK", f"{free_mb:.0f} MB free"])
    except OSError as exc:
        checks.append(["Disk space", "WARN", str(exc)])

    is_running = bot.running()
    if is_running:
        snap = bot.read_status()
        issues = _snapshot_health_issues(snap)
        checks.append(
            [
                "Engine process",
                "FAIL" if issues else "RUNNING",
                f"pid={bot.read_pid()}" + (f" ({'; '.join(issues)})" if issues else ""),
            ]
        )
    else:
        checks.append(["Engine process", "STOPPED", f"pid={bot.read_pid()}"])

    typer.echo(tabulate(checks, headers=["Check", "Status", "Detail"], tablefmt="github"))
    if any(row[1] == "FAIL" for row in checks):
        raise typer.Exit(ExitCode.ERROR)


@app.command("reset-drawdown")
def reset_drawdown(
    name: Optional[str] = typer.Argument(None, help="Bot DB name (default: current bot)."),
) -> None:
    """Clear persisted drawdown high-water marks and halt flags in SQLite after manual review."""
    db_file = bot.db_path_for(name) if name else bot.resolve_db_path()
    if not db_file or not Path(db_file).is_file():
        typer.echo("No trade database found.", err=True)
        raise typer.Exit(ExitCode.NOT_FOUND)
    db = LedgerDB(db_path=db_file)
    try:
        db.delete_runtime_state(DRAWDOWN_STATE_KEY)
    finally:
        db.close()
    typer.echo(f"Cleared persisted drawdown state in {db_file}.")


@app.command("alert-test")
def alert_test(
    message: str = typer.Option("This is a test alert from nabot.", "--message", "-m", help="Custom test message body."),
    config: str = typer.Option("conf_okx_multi.yml", "--config", help="Bot config name for message header."),
    daily_report: bool = typer.Option(False, "--daily-report", help="Send a preview of the daily position report using current status.json."),
) -> None:
    """Send a test notification to configured Telegram / webhook alert channels."""
    from nabot.okx.ws import resolve_http_proxy

    load_compose_env_defaults()
    try:
        bot_name = load_bot_config(config).name
    except Exception:
        bot_name = "nabot"
    alerter = AlertDispatcher(bot_name=bot_name)
    if not alerter.enabled:
        detail = alerter.describe_channels()
        typer.echo(
            f"Alerts are not configured ({detail}). Run `nabot setup --telegram` or set NABOT_TELEGRAM_BOT_TOKEN & NABOT_TELEGRAM_CHAT_ID.",
            err=True,
        )
        raise typer.Exit(ExitCode.ERROR)

    proxy = resolve_http_proxy()
    typer.echo(f"Channels: {alerter.describe_channels()} | proxy: {proxy or 'direct'}")
    if daily_report:
        from datetime import datetime
        from nabot.runtime.daily_report import collect_24h_stats, format_daily_report, resolve_report_tz

        snap = bot.read_status() or {"running": False}
        db_file = bot.resolve_db_path()
        ledger = LedgerDB(db_path=db_file) if (db_file and Path(db_file).is_file()) else None
        try:
            stats = collect_24h_stats(ledger)
        finally:
            if ledger is not None:
                ledger.close()
        now_local = datetime.now(resolve_report_tz())
        title = f"📅 每日持仓日报预览 ({now_local.strftime('%Y-%m-%d')})"
        body = format_daily_report(snap, bot_name=bot_name, report_dt=now_local, stats_24h=stats)
        results = asyncio.run(alerter.send_detailed("INFO", title, body))
    else:
        results = asyncio.run(alerter.send_detailed("INFO", "Alert test", message))
    if not results:
        typer.echo("No alert channels delivered.", err=True)
        raise typer.Exit(ExitCode.ERROR)
    failed = False
    for channel, (ok, detail) in results.items():
        status_label = "OK" if ok else "FAIL"
        typer.echo(f"  [{status_label}] {channel}: {detail}")
        if not ok:
            failed = True
    if failed:
        raise typer.Exit(ExitCode.ERROR)


@app.command("setup")
def setup_cmd(
    replace_keys: bool = typer.Option(False, "--replace-keys", help="Re-enter OKX API credentials."),
    telegram: bool = typer.Option(False, "--telegram", help="Configure Telegram bot alerting and send a test message."),
) -> None:
    """Interactive one-time setup for keystore password, OKX API keys, proxy, and Telegram alerts."""
    from scripts.ensure_setup import ensure, setup_telegram

    if telegram:
        setup_telegram()
        return
    ensure(replace_keys=replace_keys)


@app.command("tca")
def tca(
    days: float = typer.Option(7.0, "--days", help="Lookback window in days."),
    db: Optional[str] = typer.Option(None, "--db", help="Optional explicit SQLite DB path."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Show execution Transaction Cost Analysis (Maker fill rate, timeouts, slippage bps)."""
    resolved = db or bot.resolve_db_path()
    if not resolved or not Path(resolved).is_file():
        typer.echo(f"SQLite ledger not found: {resolved or '(none)'}", err=True)
        raise typer.Exit(ExitCode.ERROR)
    ledger = LedgerDB(db_path=resolved)
    try:
        summary = ledger.get_execution_tca_summary(days=days)
    finally:
        ledger.close()
    if as_json:
        typer.echo(json.dumps(summary, indent=2))
        return
    typer.echo(f"Execution TCA (last {days:g}d) — db={resolved}")
    if int(summary.get("total_orders") or 0) == 0:
        typer.echo("  No ExecutionTca rows recorded yet.")
        return
    mf = summary.get("maker_fill_rate")
    ws = summary.get("weighted_slippage_bps")
    avg_s = summary.get("avg_slippage_bps")
    lat = summary.get("avg_latency_ms")
    typer.echo(f"  Orders: {summary['total_orders']} (filled: {summary['filled_orders']})")
    typer.echo(
        f"  Maker: {summary['maker_fills']}/{summary['maker_attempts']} "
        f"({f'{mf*100:.1f}%' if mf is not None else 'n/a'}) | timeouts: {summary['maker_timeouts']}"
    )
    typer.echo(
        f"  Slippage: weighted={f'{ws:+.2f}bps' if ws is not None else 'n/a'} | "
        f"avg={f'{avg_s:+.2f}bps' if avg_s is not None else 'n/a'}"
    )
    typer.echo(
        f"  Notional: ${summary['total_notional_usd']:,.2f} | "
        f"Fees: ${summary['total_fee_usd']:,.4f} | "
        f"Avg latency: {f'{lat:.1f}ms' if lat is not None else 'n/a'}"
    )


@app.command("attribution")
def attribution(
    days: float = typer.Option(7.0, "--days", help="Lookback window in days."),
    db: Optional[str] = typer.Option(None, "--db", help="Optional explicit SQLite DB path."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Show hourly mark-to-market PnL attribution per virtual sleeve (including erc_shadow)."""
    resolved = db or bot.resolve_db_path()
    if not resolved or not Path(resolved).is_file():
        typer.echo(f"SQLite ledger not found: {resolved or '(none)'}", err=True)
        raise typer.Exit(ExitCode.ERROR)
    ledger = LedgerDB(db_path=resolved)
    try:
        data = ledger.get_sleeve_attribution(days=days)
    finally:
        ledger.close()
    if as_json:
        typer.echo(json.dumps(data, indent=2))
        return
    typer.echo(f"Sleeve Attribution (last {days:g}d) — db={resolved}")
    if not data:
        typer.echo("  No SleeveAttribution rows recorded yet.")
        return
    for sleeve, vals in sorted(data.items()):
        typer.echo(
            f"  {sleeve:<14} pnl={vals['pnl_usd']:+10.2f} USDT | "
            f"cum={vals['cum_pnl_usd']:+10.2f} | avg_gross=${vals['avg_gross_usd']:10,.2f} | "
            f"hours={vals['hours']}"
        )


@app.command("pause")
def pause_cmd(
    reason: str = typer.Option("cli", "--reason", help="Optional reason recorded in pause.req."),
) -> None:
    """Enter PAUSED close-only mode (no new entries; exits and disaster stops stay active)."""
    bot.set_paused(reason)
    typer.echo(f"PAUSE requested (reason={reason!r}). Engine will stop opening new entries on next tick.")


@app.command("resume")
def resume_cmd() -> None:
    """Clear PAUSED mode and resume normal trading."""
    bot.clear_paused()
    typer.echo("RESUME requested. Engine will resume normal trading on next tick.")


@app.command("flatten")
def flatten_cmd(
    yes: bool = typer.Option(False, "--yes", help="Confirm emergency cancel-all + market-close + stop."),
    reason: str = typer.Option("cli", "--reason", help="Optional reason recorded in flatten.req."),
) -> None:
    """Emergency flatten: cancel all pending orders, market-close all managed SWAPs & Carry SPOT, and stop."""
    if not yes:
        typer.echo("Refusing to flatten without --yes.", err=True)
        raise typer.Exit(ExitCode.ERROR)
    bot.request_flatten(reason)
    typer.echo(f"FLATTEN requested (reason={reason!r}). Engine will cancel orders, close all managed legs, and stop.")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
