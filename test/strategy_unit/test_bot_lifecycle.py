"""Exercise native lifecycle commands with a fake Python runner; never start a trading process."""
import copy
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import wait_for_bot_ready as readiness

ROOT = Path(__file__).resolve().parents[2]
CONFIG = "conf_okx_multi.yml"


@pytest.fixture
def fake_python(tmp_path):
    py = tmp_path / "fake_python"
    py.write_text('''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["PY_CALLS"], "a") as log:
    log.write(json.dumps(args) + "\\n")
if args[:2] == ["-m", "hummingbot.cli.main"] and len(args) >= 3:
    cmd = args[2]
    if cmd == "stop":
        print("stop result")
        sys.exit(int(os.environ.get("STOP_EXIT", "0")))
    if cmd == "status":
        print("status result")
        sys.exit(int(os.environ.get("STATUS_EXIT", "0")))
    if cmd == "start":
        sys.exit(int(os.environ.get("START_EXIT", "0")))
if args[:2] == ["-m", "scripts.validate_mean_reversion"]:
    sys.exit(int(os.environ.get("VALIDATE_EXIT", "0")))
if args[:2] == ["-m", "scripts.wait_for_bot_ready"]:
    sys.exit(int(os.environ.get("WAIT_EXIT", "0")))
''')
    py.chmod(0o755)
    calls = tmp_path / "calls.jsonl"
    env = dict(os.environ, PY_CALLS=str(calls))

    def run(target, **updates):
        cwd = ROOT.parent if (ROOT.parent / "Makefile").exists() else ROOT
        result = subprocess.run(
            ["make", target, f"PYTHON={py}"],
            cwd=cwd,
            env=dict(env, **updates),
            capture_output=True,
            text=True,
            timeout=10,
        )
        logged = [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
        return result, logged

    return run


@pytest.mark.parametrize("code", ["0", "2", "3"])
def test_stop_is_idempotent_on_not_running_codes(monkeypatch, tmp_path, code):
    fake_py = tmp_path / "fake_python"
    fake_py.write_text(f'''#!/usr/bin/env python3
import sys
if sys.argv[1:4] == ["-m", "hummingbot.cli.main", "stop"]:
    sys.exit({code})
''')
    fake_py.chmod(0o755)
    fake_venv = tmp_path / ".venv" / "bin"
    fake_venv.mkdir(parents=True)
    fake_venv_py = fake_venv / "python"
    fake_venv_py.symlink_to(fake_py)
    script = tmp_path / "scripts" / "hbot_control.sh"
    script.parent.mkdir(parents=True)
    script.write_text((ROOT / "scripts" / "hbot_control.sh").read_text(encoding="utf-8"), encoding="utf-8")
    result = subprocess.run(["sh", str(script), "stop"], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0


@pytest.mark.parametrize("code", ["1", "5"])
def test_real_stop_failures_are_not_suppressed(tmp_path, code):
    fake_py = tmp_path / "fake_python"
    fake_py.write_text(f'''#!/usr/bin/env python3
import sys
sys.stderr.write("stop failed\\n")
sys.exit({code})
''')
    fake_py.chmod(0o755)
    fake_venv = tmp_path / ".venv" / "bin"
    fake_venv.mkdir(parents=True)
    (fake_venv / "python").symlink_to(fake_py)
    script = tmp_path / "scripts" / "hbot_control.sh"
    script.parent.mkdir(parents=True)
    script.write_text((ROOT / "scripts" / "hbot_control.sh").read_text(encoding="utf-8"), encoding="utf-8")
    result = subprocess.run(["sh", str(script), "stop"], capture_output=True, text=True, timeout=10)
    assert result.returncode != 0


def test_start_waits_for_readiness_and_propagates_timeout(fake_python):
    result, calls = fake_python("start", WAIT_EXIT="5", SKIP_SETUP="1", HBOT_PASSWORD="test")
    assert result.returncode != 0
    assert calls[0] == ["-m", "scripts.validate_mean_reversion", "--config", CONFIG]
    assert calls[1] == ["-m", "hummingbot.cli.main", "start", CONFIG, "--v2-script", "--replace"]
    assert calls[2] == ["-m", "scripts.wait_for_bot_ready", "--config", CONFIG, "--timeout", "120"]


def test_failed_validation_does_not_start_bot(fake_python):
    result, calls = fake_python("start", VALIDATE_EXIT="1", SKIP_SETUP="1", HBOT_PASSWORD="test")
    assert result.returncode != 0
    assert len(calls) == 1


def ready_snapshot():
    return {"pid": 22, "running": True, "updated_at": 100,
            "engine": {"strategy_running": True, "clock_running": True,
                       "connectors": {"okx_perpetual": {"ready": True, "trading_pairs": ["BTC-USDT"]}}},
            "format_status": "Controller: btc\nMean reversion | z=1 | outside_entry_band"}


def run_wait(monkeypatch, snapshots, timeout=5, alive=True, config=CONFIG):
    state = {"snapshot": ready_snapshot(), "now": 0}
    iterator = iter(snapshots)

    def refresh(timeout):
        state["snapshot"] = next(iterator, state["snapshot"])

    def sleep(seconds):
        state["now"] += seconds

    monkeypatch.setattr(readiness.time, "monotonic", lambda: state["now"])
    monkeypatch.setattr(readiness.time, "sleep", sleep)
    bot = SimpleNamespace(read_pid=lambda: 22, is_engine_pid=lambda pid: alive,
                          read_meta=lambda: {"file": config, "started_at": 10},
                          read_status=lambda: state["snapshot"])
    return readiness.wait_for_ready(bot, refresh, CONFIG, timeout)


def test_waits_through_connector_and_candle_warmup(monkeypatch, capsys):
    connector = ready_snapshot()
    connector["updated_at"] = 101
    connector["engine"]["connectors"]["okx_perpetual"]["ready"] = False
    connector["format_status"] = "Market connectors are not ready."
    candles = ready_snapshot()
    candles["updated_at"] = 102
    candles["format_status"] = "Controller: btc\nMean reversion | z=n/a | waiting_for_data: candles=12/50"
    ready = ready_snapshot()
    ready["updated_at"] = 103
    assert run_wait(monkeypatch, [connector, candles, ready]) == 0
    output = capsys.readouterr().out
    assert "market connector initializing" in output
    assert "candles=12/50" in output
    assert "Ready:" in output


@pytest.mark.parametrize("change", [{}, {"pid": 21, "updated_at": 101},
                                  {"running": False, "updated_at": 101}, {"updated_at": 9}])
def test_stale_or_previous_run_snapshot_never_reports_ready(monkeypatch, change):
    snapshot = ready_snapshot()
    snapshot.update(change)
    assert run_wait(monkeypatch, [snapshot]) == 5


def test_timeout_reports_pending_dependencies(monkeypatch, capsys):
    snapshots = []
    for timestamp in range(101, 105):
        snapshot = ready_snapshot()
        snapshot["updated_at"] = timestamp
        snapshot["format_status"] = "Mean reversion | z=n/a | leverage_not_ready"
        snapshots.append(snapshot)
    assert run_wait(monkeypatch, snapshots) == 5
    output = capsys.readouterr().out
    assert "leverage_not_ready" in output
    assert "does not stop or restart" in output


def test_stopped_process_fails_without_refresh(monkeypatch):
    assert run_wait(monkeypatch, [], alive=False) == 3


def test_wrong_config_cannot_pass_readiness(monkeypatch):
    assert run_wait(monkeypatch, [], config="other.yml") == 4


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeout_is_rejected(timeout):
    assert readiness.wait_for_ready(Mock(), Mock(), CONFIG, timeout) == 4


def test_absent_engine_connectors_and_format_status_are_pending():
    assert len(readiness.pending_dependencies({})) == 3
    snapshot = copy.deepcopy(ready_snapshot())
    snapshot["engine"]["clock_running"] = False
    assert readiness.pending_dependencies(snapshot) == ["strategy/clock initializing"]
