#!/usr/bin/env bash
# Cron-ready external heartbeat probe (dead-man switch).
# Example cron (every minute):
#   * * * * * NABOT_HEARTBEAT_URL=https://hc-ping.com/<uuid> /home/bastnana/quant_okx_trader/deploy/heartbeat.sh
set -euo pipefail

ROOT="${OKX_TRADER_ROOT:-$(cd -- "$(dirname -- "$0")/.." && pwd)}"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"

if [ -r /etc/nabot/env ]; then
    set -a
    # shellcheck disable=SC1091
    source /etc/nabot/env
    set +a
elif [ -r "$ROOT/.compose.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$ROOT/.compose.env"
    set +a
fi

if "$PY" -m nabot.cli.main status --json >/dev/null 2>&1; then
    if [ -n "${NABOT_HEARTBEAT_URL:-}" ]; then
        curl -fsS -m 10 --retry 2 "$NABOT_HEARTBEAT_URL" >/dev/null
    fi
else
    rc=$?
    if [ -n "${NABOT_HEARTBEAT_URL:-}" ]; then
        curl -fsS -m 10 "${NABOT_HEARTBEAT_URL%/}/fail" >/dev/null || true
    fi
    exit "$rc"
fi
