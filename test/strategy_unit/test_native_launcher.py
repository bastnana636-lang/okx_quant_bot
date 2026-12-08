from pathlib import Path

import pytest

import native.launcher as launcher
from native.launcher import LauncherError, _is_protected, python_executable, sync_payload
from scripts.ensure_setup import (
    needs_setup,
    normalize_proxy,
    parse_env,
    proxy_env_vars,
    render_env,
    setup_status,
    shell_exports,
)


def test_runtime_and_credentials_are_protected():
    assert _is_protected(Path(".compose.env"))
    assert _is_protected(Path(".venv/bin/python"))
    assert _is_protected(Path("conf/connectors/okx_perpetual.yml"))
    assert _is_protected(Path("conf/controllers/conf_okx_pmm_btc.yml"))
    assert _is_protected(Path("conf/.password_verification"))
    assert _is_protected(Path("logs/bot.log"))
    assert not _is_protected(Path("controllers/market_making/pmm_simple.py"))


def test_sync_payload_updates_code_and_preserves_user_data(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    (source / "scripts").mkdir(parents=True)
    (source / "controllers" / "market_making").mkdir(parents=True)
    (source / "conf" / "controllers").mkdir(parents=True)
    (source / "scripts" / "v2_with_controllers.py").write_text("# runner\n", encoding="utf-8")
    (source / "controllers" / "market_making" / "pmm_simple.py").write_text("new code\n", encoding="utf-8")
    (source / "conf" / "controllers" / "bot.yml").write_text("new default\n", encoding="utf-8")
    (destination / "controllers" / "market_making").mkdir(parents=True)
    (destination / "conf" / "controllers").mkdir(parents=True)
    (destination / "controllers" / "market_making" / "pmm_simple.py").write_text("old code\n", encoding="utf-8")
    (destination / "conf" / "controllers" / "bot.yml").write_text("user config\n", encoding="utf-8")

    sync_payload(source, destination, "2.0.0")

    assert (destination / "controllers" / "market_making" / "pmm_simple.py").read_text() == "new code\n"
    assert (destination / "conf" / "controllers" / "bot.yml").read_text() == "user config\n"
    assert (destination / ".native-version").read_text() == "2.0.0\n"


def test_python_executable_prefers_local_venv(tmp_path):
    venv_py = tmp_path / ".venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("", encoding="utf-8")
    assert python_executable(tmp_path) == str(venv_py)


def test_start_bot_runs_native_sequence_without_docker(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(launcher, "prepare", lambda: tmp_path)
    monkeypatch.setattr(launcher, "python_executable", lambda root: "/fake/python")
    monkeypatch.setattr(launcher, "load_environment", lambda root: {"HBOT_PASSWORD": "pw", "OKX_HTTP_PROXY": ""})

    def fake_run(command, root, *, env=None, check=True):
        calls.append(command)
        return None

    monkeypatch.setattr(launcher, "run", fake_run)
    assert launcher.start_bot() == 0
    assert calls == [
        ["/fake/python", "-m", "scripts.validate_mean_reversion", "--config", launcher.CONFIG],
        ["/fake/python", "-m", "hummingbot.cli.main", "start", launcher.CONFIG, "--v2-script", "--replace"],
        ["/fake/python", "-m", "scripts.wait_for_bot_ready", "--config", launcher.CONFIG, "--timeout", str(launcher.READY_TIMEOUT)],
    ]


def test_start_bot_requires_password(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "prepare", lambda: tmp_path)
    monkeypatch.setattr(launcher, "python_executable", lambda root: "/fake/python")
    monkeypatch.setattr(launcher, "load_environment", lambda root: {})

    with pytest.raises(LauncherError, match="HBOT_PASSWORD"):
        launcher.start_bot()


def test_setup_status_and_env_round_trip():
    env = parse_env("HBOT_PASSWORD=secret\n# note\nOKX_HTTP_PROXY=\n")
    assert env["HBOT_PASSWORD"] == "secret"
    assert env["OKX_HTTP_PROXY"] == ""
    assert "note" not in render_env(env)
    status = setup_status(env, password_exists=True, connector_exists=False)
    assert needs_setup(status) is True
    status["connector"] = True
    assert needs_setup(status) is False
    assert normalize_proxy("http://host.docker.internal:7897") == "http://127.0.0.1:7897"
    assert proxy_env_vars("http://host.docker.internal:7897")["HTTPS_PROXY"] == "http://127.0.0.1:7897"
    exported = shell_exports({"HBOT_PASSWORD": "a'b"})
    assert exported == "export HBOT_PASSWORD='a'\\''b'"
