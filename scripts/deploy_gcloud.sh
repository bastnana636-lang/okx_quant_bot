#!/usr/bin/env bash
set -euo pipefail

# One-click GCloud deployment script for nabot.
# Defaults match GCLOUD.md (override via flags or environment variables).
PROJECT="${GCLOUD_PROJECT:-quant-515612}"
ZONE="${GCLOUD_ZONE:-asia-east2-c}"
INSTANCE="${GCLOUD_INSTANCE:-instance-20261127-094048}"
REMOTE_USER="${GCLOUD_USER:-bastnana}"
REMOTE_DIR="${REMOTE_DIR:-/home/${REMOTE_USER}/quant_okx_trader}"
DRY_RUN=0
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --project) PROJECT="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --instance) INSTANCE="$2"; shift 2 ;;
    --user) REMOTE_USER="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [--skip-tests] [--project P] [--zone Z] [--instance I] [--user U] [--remote-dir D]"
      exit 0
      ;;
    *)
      echo "Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

run_or_echo() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

PYTHON_BIN=".venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo "==> Step 1/4: Local validate & unit tests"
  run_or_echo "$PYTHON_BIN" -m compileall -q nabot controllers scripts native
  run_or_echo "$PYTHON_BIN" -m nabot.cli.main validate --config conf_okx_multi.yml
  run_or_echo "$PYTHON_BIN" -m pytest -q test/nabot/ test/strategy_unit/
else
  echo "==> Step 1/4: Skipped (--skip-tests)"
fi

TARBALL="/tmp/okx_sync_$(date +%Y%m%d_%H%M%S).tar.gz"
trap 'rm -f "$TARBALL"' EXIT

echo "==> Step 2/4: Packaging HEAD into $TARBALL"
run_or_echo git archive --format=tar.gz -o "$TARBALL" HEAD -- \
  nabot/ controllers/ conf/controllers/ conf/scripts/ scripts/ native/ deploy/ \
  chop_strategies.py okx_human_trader.py regime_engine.py Makefile pyproject.toml \
  setup/requirements-prod.txt setup/requirements.txt README.md

echo "==> Step 3/4: Uploading to ${REMOTE_USER}@${INSTANCE}:${TARBALL}"
run_or_echo gcloud compute scp --zone "$ZONE" --project "$PROJECT" \
  "$TARBALL" "${REMOTE_USER}@${INSTANCE}:/tmp/okx_sync.tar.gz"

echo "==> Step 4/4: Remote backup, staged validation, atomic swap, restart, rollback-on-fail"
REMOTE_CMD=$(cat <<EOF
set -euo pipefail
cd "${REMOTE_DIR}"

# 1. Mandatory pre-deploy SQLite backup (fail hard if backup fails)
if [[ -x deploy/backup-sqlite.sh ]]; then
  ./deploy/backup-sqlite.sh
fi

# 2. Extract into staging directory and validate BEFORE touching live code
STAGE_DIR="/tmp/nabot_stage_\$\$"
ROLLBACK_TAR="/tmp/nabot_rollback_\$\$.tar.gz"
cleanup() {
  rm -rf "\$STAGE_DIR" /tmp/okx_sync.tar.gz
}
trap cleanup EXIT

mkdir -p "\$STAGE_DIR"
tar -xzf /tmp/okx_sync.tar.gz -C "\$STAGE_DIR"
"${REMOTE_DIR}/.venv/bin/python" -m compileall -q "\$STAGE_DIR/nabot" "\$STAGE_DIR/controllers" "\$STAGE_DIR/scripts"
OKX_TRADER_ROOT="\$STAGE_DIR" PYTHONPATH="\$STAGE_DIR" "${REMOTE_DIR}/.venv/bin/python" -m nabot.cli.main validate --config conf_okx_multi.yml

# 3. Snapshot current live code for automatic rollback
tar -czf "\$ROLLBACK_TAR" \
  nabot/ controllers/ conf/controllers/ conf/scripts/ scripts/ native/ deploy/ \
  chop_strategies.py okx_human_trader.py regime_engine.py Makefile pyproject.toml \
  setup/requirements-prod.txt setup/requirements.txt README.md 2>/dev/null || true

rollback() {
  echo "ERROR: Deployment health check failed; rolling back live code!" >&2
  if [[ -f "\$ROLLBACK_TAR" ]]; then
    tar -xzf "\$ROLLBACK_TAR" -C "${REMOTE_DIR}"
    sudo cp deploy/nabot.service /etc/systemd/system/nabot.service
    sudo systemctl daemon-reload
    sudo systemctl restart nabot || true
  fi
}

# 4. Apply staged files and sync production Python deps if requirements changed
REQ_OLD_HASH="\$(sha256sum setup/requirements-prod.txt 2>/dev/null | awk '{print \$1}' || true)"
REQ_NEW_HASH="\$(sha256sum "\$STAGE_DIR/setup/requirements-prod.txt" 2>/dev/null | awk '{print \$1}' || true)"
tar -xzf /tmp/okx_sync.tar.gz -C "${REMOTE_DIR}"
if [[ -n "\$REQ_NEW_HASH" && "\$REQ_OLD_HASH" != "\$REQ_NEW_HASH" ]]; then
  echo "==> requirements-prod.txt changed; syncing .venv"
  .venv/bin/pip install --no-cache-dir -r setup/requirements-prod.txt
fi

.venv/bin/python -m nabot.cli.main validate --config conf_okx_multi.yml
sudo cp deploy/nabot.service /etc/systemd/system/nabot.service
sudo systemctl daemon-reload
sudo systemctl restart nabot
if ! .venv/bin/python -m scripts.wait_for_bot_ready --config conf_okx_multi.yml --timeout 120; then
  rollback
  exit 1
fi
rm -f "\$ROLLBACK_TAR"
.venv/bin/python -m nabot.cli.main status
EOF
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] gcloud compute ssh --zone $ZONE $INSTANCE --project $PROJECT --command '<remote deploy script>'"
else
  gcloud compute ssh --zone "$ZONE" "$INSTANCE" --project "$PROJECT" --command "$REMOTE_CMD"
fi

echo "==> Done."
