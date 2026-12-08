"""Unit tests for pure-Python keystore encryption and OKX ticker deduplication (no hummingbot)."""

from __future__ import annotations

import asyncio
import binascii
import json
from decimal import Decimal

from aioresponses import aioresponses
import pytest

from banot.config.secrets import (
    ETHKeyFileSecretManger,
    _create_v3_keyfile_json,
    store_password_verification,
    validate_password,
)
from banot.okx.client import OKXPerpClient


def test_eth_keyfile_secret_manager_pbkdf2_and_scrypt_round_trip(tmp_path):
    mgr = ETHKeyFileSecretManger("my-secret-pw")
    store_password_verification(mgr, conf_dir=tmp_path)
    assert validate_password(mgr, conf_dir=tmp_path) is True
    assert validate_password(ETHKeyFileSecretManger("wrong-pw"), conf_dir=tmp_path) is False

    enc = mgr.encrypt_secret_value("api_key", "okx-key-123")
    assert mgr.decrypt_secret_value("api_key", enc) == "okx-key-123"

    # Explicit scrypt V3 keyfile compatibility + short IV padding check
    keyfile = _create_v3_keyfile_json(b"scrypt-secret", b"pw2", kdf="scrypt", work_factor=16)
    keyfile["crypto"]["cipherparams"]["iv"] = keyfile["crypto"]["cipherparams"]["iv"].lstrip("0") or "0"
    blob = binascii.hexlify(json.dumps(keyfile).encode()).decode()
    assert ETHKeyFileSecretManger("pw2").decrypt_secret_value("x", blob) == "scrypt-secret"
    with pytest.raises(ValueError, match="MAC mismatch"):
        ETHKeyFileSecretManger("bad").decrypt_secret_value("x", blob)


def test_okx_perp_client_parses_swap_tickers():
    async def _run():
        client = OKXPerpClient(api_key="k", secret_key="s", passphrase="p", trading_pairs=["BTC-USDT", "ETH-USDT"])
        try:
            with aioresponses() as mocked:
                mocked.get(
                    "https://www.okx.com/api/v5/market/tickers?instType=SWAP",
                    payload={
                        "code": "0",
                        "data": [
                            {"instId": "BTC-USDT-SWAP", "last": "100000"},
                            {"instId": "ETH-USDT-SWAP", "last": "3500.5"},
                        ],
                    },
                )
                return await client.get_last_traded_prices()
        finally:
            await client.stop()

    prices = asyncio.run(_run())
    assert prices["BTC-USDT"] == Decimal("100000")
    assert prices["ETH-USDT"] == Decimal("3500.5")
