"""Encrypt OKX API credentials locally for banot.

Writes encrypted credentials via ``banot.config.secrets.save_okx_credentials`` using
``conf/.setup_keys.json`` and ``HBOT_PASSWORD``. Always deletes the plaintext
key file before exiting.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("OKX_TRADER_ROOT", Path(__file__).resolve().parents[1])).resolve()
KEYS_PATH = ROOT / "conf" / ".setup_keys.json"


def main() -> None:
    password = os.environ.get("HBOT_PASSWORD") or ""
    if not password:
        sys.stderr.write("HBOT_PASSWORD is not set\n")
        sys.exit(1)
    if not KEYS_PATH.is_file():
        sys.stderr.write("setup key file is missing\n")
        sys.exit(1)
    try:
        payload = json.loads(KEYS_PATH.read_text(encoding="utf-8"))
        for field in ("okx_perpetual_api_key", "okx_perpetual_secret_key", "okx_perpetual_passphrase"):
            if not payload.get(field):
                sys.stderr.write(f"missing {field}\n")
                sys.exit(1)

        from banot.config.secrets import save_okx_credentials

        save_okx_credentials(
            password=password,
            api_key=payload["okx_perpetual_api_key"],
            secret_key=payload["okx_perpetual_secret_key"],
            passphrase=payload["okx_perpetual_passphrase"],
            conf_dir=ROOT / "conf",
        )
    except ValueError as exc:
        sys.stderr.write(f"{exc}\n")
        sys.exit(1)
    finally:
        KEYS_PATH.unlink(missing_ok=True)
    print("okx_perpetual keys saved")


if __name__ == "__main__":
    main()
