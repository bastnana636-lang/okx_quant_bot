"""Phase 5 tests: TradingEngine snapshot/drawdown/reconcile and Typer CLI commands."""

from __future__ import annotations

from pathlib import Path
from typer.testing import CliRunner

from banot.cli.main import app


def test_cli_version_validate_doctor_and_status_stopped(tmp_path: Path, monkeypatch):
    runner = CliRunner()

    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert "banot 2.0.0" in res_ver.stdout

    res_val = runner.invoke(app, ["validate", "--config", "conf_okx_multi.yml"])
    assert res_val.exit_code == 0
    assert "Validated 11 pair configs" in res_val.stdout

    res_doc = runner.invoke(app, ["doctor", "--config", "conf_okx_multi.yml"])
    assert res_doc.exit_code == 0
    assert "conf_okx_multi.yml" in res_doc.stdout

    # Isolated empty root -> status reports STOPPED with exit code 3
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    res_st = runner.invoke(app, ["status"])
    assert res_st.exit_code == 3
    assert "STOPPED" in res_st.stdout
