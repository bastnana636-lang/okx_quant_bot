#!/bin/sh
# Keep make stop / status idempotent in local banot execution.
set -eu

action=${1:?Expected stop or status}
case "$action" in
    stop|status) ;;
    *) echo "Expected stop or status" >&2; exit 1 ;;
esac

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON="$ROOT/.venv/bin/python"
elif [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
    PYTHON="$ROOT/.venv/Scripts/python.exe"
else
    PYTHON="${PYTHON:-python3}"
fi

if [ "$action" = status ]; then
    exec "$PYTHON" -m hummingbot.cli.main status
fi

if output=$("$PYTHON" -m hummingbot.cli.main stop 2>&1); then
    printf '%s\n' "$output"
else
    code=$?
    case "$code" in
        # banot/hbot's stable NOT_FOUND / NOT_RUNNING exit codes.
        2|3) echo "banot is already stopped." ;;
        *) printf '%s\n' "$output" >&2; exit "$code" ;;
    esac
fi
