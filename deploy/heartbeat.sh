#!/usr/bin/env bash
# Cron-ready external heartbeat probe (dead-man switch).
# Example cron (every minute):
#   * * * * * BANOT_HEARTBEAT_URL=https://hc-ping.com/<uuid> /home/bastnana/quant_okx_trader/deploy/heartbeat.sh
set -euo pipefail

ROOT="${OKX_TRADER_ROOT:-$(cd -- "$(dirname -- "$0")/.." && pwd)}"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"

if "$PY" -m banot.cli.main status --json >/dev/null 2>&1; then
    if [ -n "${BANOT_HEARTBEAT_URL:-}" ]; then
        curl -fsS -m 10 --retry 2 "$BANOT_HEARTBEAT_URL" >/dev/null
    fi
else
    rc=$?
    if [ -n "${BANOT_HEARTBEAT_URL:-}" ]; then
        curl -fsS -m 10 "${BANOT_HEARTBEAT_URL%/}/fail" >/dev/null || true
    fi
    exit "$rc"
fi
