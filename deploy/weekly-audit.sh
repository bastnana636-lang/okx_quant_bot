#!/usr/bin/env bash
# Cron-ready runner for weekly parity audits and Day-30 Go/No-Go acceptance checks.
#
# Example crontab entries (UTC or server local time):
#   # Every Sunday at 22:00: 7-day weekly parity audit + archive + Telegram HTML (auto if configured)
#   0 22 * * 0 /home/bastnana/quant_okx_trader/deploy/weekly-audit.sh
#
#   # On Day 30 (e.g. 2027-02-01 22:00): 30-day scale-up acceptance audit
#   0 22 1 2 * MODE=acceptance DAYS=30 /home/bastnana/quant_okx_trader/deploy/weekly-audit.sh
#
# Optional env overrides:
#   MODE=weekly|acceptance   (default: weekly)
#   DAYS=<num>               (default: 7 for weekly, 30 for acceptance)
#   OUT_DIR=<path>           (default: $ROOT/data/reports/parity)
#   SEND_TG=auto|1|0         (default: auto -> send if TG token & chat_id are set)
#   STRICT_EXIT=1|0          (default: 0 -> exit 2 on NO_GO when 1)
#   MAX_GROSS_LEV=<num>      (default: 3.0)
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

MODE="${MODE:-weekly}"
if [ -n "${DAYS:-}" ]; then
    AUDIT_DAYS="$DAYS"
elif [ "$MODE" = "acceptance" ]; then
    AUDIT_DAYS="30"
else
    AUDIT_DAYS="7"
fi

OUT_DIR="${OUT_DIR:-$ROOT/data/reports/parity}"
SEND_TG="${SEND_TG:-auto}"
STRICT_EXIT="${STRICT_EXIT:-0}"
MAX_GROSS_LEV="${MAX_GROSS_LEV:-3.0}"

cd "$ROOT"

CMD=(
    "$PY" -m scripts.audit_live_parity
    --mode "$MODE"
    --days "$AUDIT_DAYS"
    --max-gross-lev "$MAX_GROSS_LEV"
    --scan-log
    --out-dir "$OUT_DIR"
)

if [ "$SEND_TG" = "1" ]; then
    CMD+=(--send-telegram)
elif [ "$SEND_TG" = "auto" ] && [ -n "${NABOT_TELEGRAM_BOT_TOKEN:-}" ] && [ -n "${NABOT_TELEGRAM_CHAT_ID:-}" ]; then
    CMD+=(--send-telegram)
fi

if [ "$STRICT_EXIT" = "1" ]; then
    CMD+=(--strict-exit)
fi

exec "${CMD[@]}"
