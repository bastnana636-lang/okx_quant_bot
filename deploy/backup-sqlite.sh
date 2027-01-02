#!/usr/bin/env bash
# Safe online SQLite backup for Nabot (WAL-safe via sqlite3 .backup).
# Example cron (daily at 03:15 UTC):
#   15 3 * * * /home/bastnana/quant_okx_trader/deploy/backup-sqlite.sh
set -euo pipefail

ROOT="${OKX_TRADER_ROOT:-$(cd -- "$(dirname -- "$0")/.." && pwd)}"
DB_PATH="${1:-$ROOT/data/conf_okx_multi.sqlite}"
BACKUP_DIR="${NABOT_BACKUP_DIR:-$ROOT/data/backups}"
RETENTION_DAYS="${NABOT_BACKUP_RETENTION_DAYS:-14}"
GCS_BUCKET="${NABOT_BACKUP_GCS_BUCKET:-}"

if [ ! -f "$DB_PATH" ]; then
    echo "DB not found: $DB_PATH" >&2
    exit 1
fi

# Prevent root cron from touching WAL/SHM files owned by the service user (e.g. bastnana).
if [ "$(id -u)" -eq 0 ]; then
    DB_OWNER="$(stat -c '%U' "$DB_PATH" 2>/dev/null || stat -f '%Su' "$DB_PATH" 2>/dev/null || true)"
    if [ -n "$DB_OWNER" ] && [ "$DB_OWNER" != "root" ]; then
        echo "ERROR: backup-sqlite.sh must run as DB owner '$DB_OWNER' (not root) to avoid WAL permission lockouts" >&2
        exit 1
    fi
fi

mkdir -p "$BACKUP_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BASE="$(basename "$DB_PATH" .sqlite)"
TMP_OUT="$BACKUP_DIR/${BASE}_${STAMP}.sqlite"
FINAL_OUT="${TMP_OUT}.gz"

if command -v sqlite3 >/dev/null 2>&1; then
    sqlite3 "$DB_PATH" ".timeout 5000" ".backup '$TMP_OUT'"
else
    "$ROOT/.venv/bin/python" -c "
import sqlite3, sys
src = sqlite3.connect(sys.argv[1], timeout=10)
dst = sqlite3.connect(sys.argv[2])
with dst:
    src.backup(dst)
dst.close(); src.close()
" "$DB_PATH" "$TMP_OUT"
fi

gzip -f "$TMP_OUT"
chmod 600 "$FINAL_OUT"

if [ -n "$GCS_BUCKET" ] && command -v gcloud >/dev/null 2>&1; then
    gcloud storage cp "$FINAL_OUT" "${GCS_BUCKET%/}/$(basename "$FINAL_OUT")"
fi

find "$BACKUP_DIR" -name "${BASE}_*.sqlite.gz" -mtime "+${RETENTION_DAYS}" -delete
echo "Backup written: $FINAL_OUT"
