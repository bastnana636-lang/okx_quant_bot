#!/usr/bin/env bash
# Idempotent cutover script from Dockerized Hummingbot -> native systemd Banot 2.0 on GCloud.
#
# Usage:
#   ./deploy/cutover-from-hummingbot.sh --dry-run
#   ./deploy/cutover-from-hummingbot.sh
#
# Rollback:
#   sudo systemctl stop banot && sudo systemctl disable banot
#   docker compose up -d hummingbot && docker exec hummingbot hbot start conf_okx_multi.yml --v2-script
#
# Post-24h-soak disk reclamation (only after verifying Banot is healthy):
#   docker system prune -af
set -euo pipefail

DRY_RUN=0
CONFIG="${CONFIG:-conf_okx_multi.yml}"
ROOT="${OKX_TRADER_ROOT:-$(cd -- "$(dirname -- "$0")/.." && pwd)}"
USER_NAME="$(id -un)"
GROUP_NAME="$(id -gn)"
MIN_FREE_MB="${BANOT_MIN_FREE_MB:-250}"

for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

run() {
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "[DRY-RUN] $*"
    else
        eval "$@"
    fi
}

echo "=== Banot Cutover Preflight (root=$ROOT config=$CONFIG dry_run=$DRY_RUN) ==="

# 1. Required credential & config files
for f in \
    "$ROOT/conf/.password_verification" \
    "$ROOT/conf/connectors/okx_perpetual.yml" \
    "$ROOT/conf/scripts/$CONFIG" \
    "$ROOT/setup/requirements-prod.txt" \
    "$ROOT/deploy/banot.service"; do
    if [ ! -f "$f" ]; then
        echo "MISSING required file: $f" >&2
        exit 1
    fi
done

# 2. Disk space check (uv + minimal .venv needs ~180MB transient)
FREE_MB="$(df -Pm "$ROOT" | awk 'NR==2 {print $4}')"
echo "Free disk on $ROOT: ${FREE_MB} MB (minimum ${MIN_FREE_MB} MB)"
if [ "$FREE_MB" -lt "$MIN_FREE_MB" ]; then
    echo "Insufficient free disk (${FREE_MB} MB < ${MIN_FREE_MB} MB). Free space before cutover." >&2
    exit 1
fi

# 3. Inspect current live positions from Hummingbot snapshot (informational)
if [ -f "$ROOT/data/bot/status.json" ]; then
    sudo python3 - "$ROOT/data/bot/status.json" <<'PY' || true
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    pos = (d.get("account_positions") or {}).get("okx_perpetual") or []
    print(f"Live Hummingbot running={d.get('running')} open_positions={len(pos)}")
    for p in pos:
        print(f"  - {p.get('trading_pair')} {p.get('side')} amt={p.get('amount')} entry={p.get('entry_price')}")
except Exception as exc:
    print(f"Could not inspect status.json: {exc}")
PY
fi

# 4. Online WAL-safe backup of production SQLite DB
DB_NAME="${CONFIG%.yml}"
DB_PATH="$ROOT/data/${DB_NAME}.sqlite"
BACKUP_DIR="$ROOT/data/backups"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if [ -f "$DB_PATH" ]; then
    echo "=== Backing up $DB_PATH ==="
    run "sudo mkdir -p '$BACKUP_DIR' && sudo chown '$USER_NAME:$GROUP_NAME' '$BACKUP_DIR'"
    TMP_BAK="$BACKUP_DIR/pre_banot_cutover_${STAMP}.sqlite"
    run "sudo python3 -c \"import sqlite3,sys; s=sqlite3.connect(sys.argv[1],timeout=15); d=sqlite3.connect(sys.argv[2]); (d.__enter__(), s.backup(d), d.__exit__(None,None,None)); d.close(); s.close()\" '$DB_PATH' '$TMP_BAK'"
    run "sudo gzip -f '$TMP_BAK' && sudo chmod 600 '${TMP_BAK}.gz' && sudo chown '$USER_NAME:$GROUP_NAME' '${TMP_BAK}.gz'"
    echo "Backup target: ${TMP_BAK}.gz"
else
    echo "No existing DB at $DB_PATH (fresh start)."
fi

# 5. Install uv (if neither uv nor venv/ensurepip is available) & create slim .venv
echo "=== Preparing slim Python runtime (.venv) ==="
if [ ! -x "$ROOT/.venv/bin/python" ]; then
    if command -v uv >/dev/null 2>&1; then
        UV_BIN="$(command -v uv)"
    elif [ -x "$HOME/.local/bin/uv" ]; then
        UV_BIN="$HOME/.local/bin/uv"
    elif python3 -c "import ensurepip" >/dev/null 2>&1; then
        UV_BIN=""
    else
        echo "Installing uv (static binary, ~40MB) because python3-venv/ensurepip is unavailable..."
        run "curl -LsSf https://astral.sh/uv/install.sh | sh"
        UV_BIN="$HOME/.local/bin/uv"
    fi

    if [ -n "${UV_BIN:-}" ]; then
        run "'$UV_BIN' venv '$ROOT/.venv'"
        run "'$UV_BIN' pip install --python '$ROOT/.venv/bin/python' --no-cache -r '$ROOT/setup/requirements-prod.txt'"
    else
        run "python3 -m venv '$ROOT/.venv'"
        run "'$ROOT/.venv/bin/python' -m pip install --no-cache-dir --upgrade pip"
        run "'$ROOT/.venv/bin/python' -m pip install --no-cache-dir -r '$ROOT/setup/requirements-prod.txt'"
    fi
else
    echo "Existing .venv found at $ROOT/.venv"
fi

# 6. Pre-validate configs before stopping live Hummingbot
echo "=== Validating Banot configuration ==="
run "cd '$ROOT' && '$ROOT/.venv/bin/python' -m banot.cli.main validate --config '$CONFIG'"

# 7. Disable legacy Hummingbot watchdog/service units and stop Dockerized Hummingbot cleanly
echo "=== Stopping Dockerized Hummingbot and disabling legacy watchdog units ==="
for legacy_unit in okx-quant-watchdog.timer okx-quant-trader.service; do
    if systemctl list-unit-files 2>/dev/null | grep -q "^${legacy_unit}"; then
        run "sudo systemctl disable --now '${legacy_unit}' || true"
    fi
done
if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'hummingbot'; then
    run "docker exec hummingbot hbot stop || true"
    run "cd '$ROOT' && docker compose stop hummingbot || docker stop hummingbot || true"
else
    echo "Hummingbot container is not running."
fi

# 8. Fix Docker root:root ownership and tighten secret permissions
echo "=== Fixing ownership and secret permissions ==="
run "sudo chown -R '$USER_NAME:$GROUP_NAME' '$ROOT/data' '$ROOT/logs' '$ROOT/conf'"
run "chmod 600 '$ROOT/conf/.password_verification' '$ROOT/conf/connectors/'*.yml"
if [ -f "$ROOT/.compose.env" ]; then
    run "chmod 600 '$ROOT/.compose.env'"
fi

# 9. Provision /etc/banot/password for systemd LoadCredential if missing
echo "=== Provisioning /etc/banot/password ==="
if ! sudo test -f /etc/banot/password; then
    if [ -f "$ROOT/.compose.env" ] && grep -q '^HBOT_PASSWORD=' "$ROOT/.compose.env"; then
        run "sudo mkdir -p /etc/banot"
        run "sudo sh -c \"grep '^HBOT_PASSWORD=' '$ROOT/.compose.env' | head -n1 | cut -d= -f2- > /etc/banot/password && chmod 600 /etc/banot/password && chown root:root /etc/banot/password\""
    else
        echo "ERROR: /etc/banot/password missing and HBOT_PASSWORD not found in .compose.env" >&2
        exit 1
    fi
else
    echo "/etc/banot/password already exists (leaving untouched)."
fi

# 10. Install, enable, and start banot.service
echo "=== Installing and starting banot.service ==="
run "sudo cp '$ROOT/deploy/banot.service' /etc/systemd/system/banot.service"
run "sudo systemctl daemon-reload"
run "sudo systemctl enable banot.service"
run "sudo systemctl restart banot.service"

# 11. Wait for readiness and run diagnostics
echo "=== Waiting for Banot readiness ==="
run "cd '$ROOT' && '$ROOT/.venv/bin/python' -m scripts.wait_for_bot_ready --config '$CONFIG' --timeout 120"
run "cd '$ROOT' && '$ROOT/.venv/bin/python' -m banot.cli.main doctor --config '$CONFIG'"
run "cd '$ROOT' && '$ROOT/.venv/bin/python' -m banot.cli.main status"

echo "=== Cutover complete ==="
echo "Monitor for 24h via: sudo journalctl -u banot -f"
echo "After 24h soak, reclaim ~5.8GB Docker disk via: docker system prune -af"
