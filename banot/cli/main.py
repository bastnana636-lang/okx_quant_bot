"""``banot`` CLI entrypoint — pure-Python start, stop, status, logs, balance, history, validate, doctor, setup."""

from __future__ import annotations

import asyncio
import json
import os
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

from banot import __version__, conf_path, root_path
from banot.config.secrets import (
    ETHKeyFileSecretManger,
    load_okx_credentials,
    okx_connector_config_path,
    password_verification_path,
    validate_password,
)
from banot.config.settings import load_bot_config
from banot.okx import constants as C
from banot.okx.client import OKXPerpClient
from banot.runtime import state as bot
from banot.storage.db import LedgerDB


class ExitCode(IntEnum):
    OK = 0
    ERROR = 1
    NOT_FOUND = 2
    NOT_RUNNING = 3
    AUTH_ERROR = 4


app = typer.Typer(
    name="banot",
    no_args_is_help=True,
    add_completion=False,
    help="Banot — Lightweight pure-Python OKX perpetual trading engine.",
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _resolve_password() -> str:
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


def _stop_running_engine(timeout: float = 30.0) -> int:
    pid = bot.read_pid()
    if pid is None:
        return ExitCode.NOT_RUNNING
    if not bot.is_engine_pid(pid):
        bot.clear_pid()
        return ExitCode.NOT_RUNNING
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        bot.clear_pid()
        return ExitCode.NOT_RUNNING

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not bot.is_engine_pid(pid):
            bot.clear_pid()
            return ExitCode.OK
        time.sleep(0.2)

    # Escalate if stuck
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    bot.clear_pid()
    return ExitCode.OK


@app.callback(invoke_without_command=True)
def _root(
    version: Optional[bool] = typer.Option(None, "--version", is_eager=True, help="Show banot version and exit."),
) -> None:
    if version:
        typer.echo(f"banot {__version__}")
        raise typer.Exit(ExitCode.OK)


@app.command("start")
def start(
    config: str = typer.Argument("conf_okx_multi.yml", help="Bot config YAML in conf/scripts/."),
    v2_script: bool = typer.Option(False, "--v2-script", help="Accepted for backward compatibility."),
    replace: bool = typer.Option(False, "--replace", help="Stop any running bot before starting."),
    demo: bool = typer.Option(False, "--demo", help="Run against OKX simulated trading (x-simulated-trading: 1)."),
    wait: float = typer.Option(20.0, "--wait", help="Seconds to wait for initial engine snapshot."),
) -> None:
    """Start the detached banot trading engine."""
    del v2_script  # Pure-Python engine always runs multi-pair strategy directly
    try:
        bot_cfg = load_bot_config(config)
    except Exception as exc:
        typer.echo(f"Invalid configuration: {exc}", err=True)
        raise typer.Exit(ExitCode.ERROR)

    password = _resolve_password()
    if not password:
        typer.echo("HBOT_PASSWORD is not set. Run `banot setup` first.", err=True)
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
    started_at = time.time()
    bot.write_meta(
        {
            "name": bot_cfg.name,
            "file": bot_cfg.config_file_name,
            "type": "banot",
            "started_at": started_at,
            "demo": demo,
        }
    )
    bot.write_loaded(bot_cfg.config_file_name, "banot")

    cmd = [
        sys.executable,
        "-m",
        "banot.runtime.engine",
        "--name",
        bot_cfg.name,
        "--config",
        bot_cfg.config_file_name,
    ]
    if demo:
        cmd.append("--demo")

    env = dict(os.environ)
    env["HBOT_PASSWORD"] = password
    env["OKX_TRADER_ROOT"] = str(root_path())
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root_path()}{os.pathsep}{existing_pp}" if existing_pp else str(root_path())

    popen_kwargs: Dict[str, Any] = {
        "cwd": str(root_path()),
        "env": env,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    else:
        popen_kwargs["start_new_session"] = True

    with open(log_path, "ab") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=log_fh, **popen_kwargs)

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
            typer.echo(f"Started banot ({bot_cfg.name}, pid={proc.pid}, pairs={len(bot_cfg.pairs)}, demo={demo}).")
            raise typer.Exit(ExitCode.OK)
        time.sleep(0.25)

    typer.echo(f"Started banot (pid={proc.pid}); still initializing (check `banot status` / `banot logs`).")


@app.command("stop")
def stop(
    timeout: float = typer.Option(30.0, "--timeout", help="Graceful stop timeout in seconds."),
) -> None:
    """Stop the running banot engine gracefully."""
    rc = _stop_running_engine(timeout=timeout)
    if rc == ExitCode.NOT_RUNNING:
        typer.echo("banot is not running.")
        raise typer.Exit(ExitCode.NOT_RUNNING)
    typer.echo("banot stopped.")


@app.command("status")
def status(
    as_json: bool = typer.Option(False, "--json", help="Emit raw JSON snapshot."),
) -> None:
    """Show current bot status, balances, open positions, and controller matrix."""
    running = bot.running()
    snap = _request_fresh_snapshot(timeout=3.0) if running else bot.read_status()
    if as_json:
        typer.echo(json.dumps(snap or {"running": running}, indent=2, default=str))
        raise typer.Exit(ExitCode.OK if running else ExitCode.NOT_RUNNING)

    if not running:
        typer.echo("banot status: STOPPED")
        if snap and snap.get("updated_at"):
            typer.echo(f"Last snapshot: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(snap['updated_at']))}")
        raise typer.Exit(ExitCode.NOT_RUNNING)

    assert snap is not None
    typer.echo(f"banot status: RUNNING (name={snap.get('name')}, pid={snap.get('pid')})")
    balances = snap.get("balances") or {}
    for conn, bals in balances.items():
        bal_str = ", ".join(f"{k}: {v:.2f}" for k, v in bals.items())
        typer.echo(f"Balances ({conn}): {bal_str or 'none'}")

    pos_rows = []
    for conn, plist in (snap.get("account_positions") or {}).items():
        for p in plist:
            pos_rows.append(
                [
                    p["trading_pair"],
                    p["side"],
                    f"{p['amount']:.4f}",
                    f"{p['entry_price']:.4f}",
                    f"{p['leverage']:.0f}x",
                    f"{p['unrealized_pnl']:+.2f}",
                ]
            )
    if pos_rows:
        typer.echo("\nOpen Positions:")
        typer.echo(tabulate(pos_rows, headers=["Pair", "Side", "Amount", "Entry", "Lev", "uPnL (USDT)"], tablefmt="github"))

    ctrls = ((snap.get("strategy_data") or {}).get("controllers") or {})
    if ctrls:
        rows = []
        for cid, info in ctrls.items():
            ci = info.get("custom_info") or {}
            perf = info.get("performance") or {}
            rows.append(
                [
                    info.get("trading_pair", cid),
                    info.get("status", "RUNNING"),
                    ci.get("rsi9", "-"),
                    ci.get("er4h", "-"),
                    f"{perf.get('realized_pnl_quote', 0.0):+.2f}",
                    f"{perf.get('unrealized_pnl_quote', 0.0):+.2f}",
                    str(ci.get("reason", "-"))[:48],
                ]
            )
        typer.echo("\nControllers:")
        typer.echo(tabulate(rows, headers=["Pair", "State", "RSI9", "ER4H", "Realized", "Unrealized", "Reason"], tablefmt="github"))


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


@app.command("doctor")
def doctor(
    config: str = typer.Option("conf_okx_multi.yml", "--config"),
) -> None:
    """Diagnose local configuration, keystore, proxy, and bot runtime state."""
    checks = []
    try:
        cfg = load_bot_config(config)
        checks.append(["Config", "OK", f"{cfg.config_file_name} ({len(cfg.pairs)} pairs)"])
    except Exception as exc:
        checks.append(["Config", "FAIL", str(exc)])

    pv = password_verification_path()
    conn = okx_connector_config_path()
    checks.append(["Keystore verification", "OK" if pv.is_file() else "MISSING", str(pv)])
    checks.append(["Encrypted OKX keys", "OK" if conn.is_file() else "MISSING", str(conn)])

    pw = _resolve_password()
    if pw and pv.is_file():
        ok = validate_password(ETHKeyFileSecretManger(pw))
        checks.append(["Keystore unlock", "OK" if ok else "FAIL", "HBOT_PASSWORD verified" if ok else "wrong password"])
    else:
        checks.append(["Keystore unlock", "WARN", "HBOT_PASSWORD not loaded in env"])

    checks.append(["Engine process", "RUNNING" if bot.running() else "STOPPED", f"pid={bot.read_pid()}"])
    typer.echo(tabulate(checks, headers=["Check", "Status", "Detail"], tablefmt="github"))


@app.command("setup")
def setup_cmd(
    replace_keys: bool = typer.Option(False, "--replace-keys", help="Re-enter OKX API credentials."),
) -> None:
    """Interactive one-time setup for keystore password, OKX API keys, and proxy."""
    from scripts.ensure_setup import ensure

    ensure(replace_keys=replace_keys)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
