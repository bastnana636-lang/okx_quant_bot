import asyncio
import binascii
import json
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from hummingbot.client.config import config_crypt
from hummingbot.client.config.config_crypt import (
    ETHKeyFileSecretManger,
    _create_v3_keyfile_json,
    store_password_verification,
    validate_password,
)
from hummingbot.core.rate_oracle.sources.okx_perpetual_rate_source import OKXPerpetualRateSource


def test_eth_keyfile_secret_manager_pbkdf2_and_scrypt_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(config_crypt, "PASSWORD_VERIFICATION_PATH", tmp_path / ".password_verification")
    mgr = ETHKeyFileSecretManger("my-secret-pw")
    store_password_verification(mgr)
    assert validate_password(mgr) is True
    assert validate_password(ETHKeyFileSecretManger("wrong-pw")) is False

    enc = mgr.encrypt_secret_value("api_key", "okx-key-123")
    assert mgr.decrypt_secret_value("api_key", enc) == "okx-key-123"

    # Explicit scrypt V3 keyfile compatibility + short IV padding check
    keyfile = _create_v3_keyfile_json(b"scrypt-secret", b"pw2", kdf="scrypt", work_factor=16)
    keyfile["crypto"]["cipherparams"]["iv"] = keyfile["crypto"]["cipherparams"]["iv"].lstrip("0") or "0"
    blob = binascii.hexlify(json.dumps(keyfile).encode()).decode()
    assert ETHKeyFileSecretManger("pw2").decrypt_secret_value("x", blob) == "scrypt-secret"
    with pytest.raises(ValueError, match="MAC mismatch"):
        ETHKeyFileSecretManger("bad").decrypt_secret_value("x", blob)


def test_okx_perpetual_rate_source_parses_tickers():
    source = OKXPerpetualRateSource()
    fake_exchange = AsyncMock()

    async def fake_api_get(path_url, params=None, limit_id=None):
        if params == {"instType": "SWAP"}:
            return {
                "data": [
                    {"instId": "BTC-USDT-SWAP", "bidPx": "99990", "askPx": "100010", "last": "100000"},
                    {"instId": "ETH-USDT-SWAP", "bidPx": "", "askPx": "", "last": "3500.5"},
                ]
            }
        return {
            "data": [
                {"instId": "BTC-USDT", "bidPx": "99000", "askPx": "99010", "last": "99005"},
                {"instId": "SOL-USDT", "bidPx": "199", "askPx": "201", "last": "200"},
            ]
        }

    fake_exchange._api_get = fake_api_get
    source._exchange = fake_exchange

    prices = asyncio.run(source.get_prices())
    assert prices["BTC-USDT"] == Decimal("100000")
    assert prices["ETH-USDT"] == Decimal("3500.5")
    assert prices["SOL-USDT"] == Decimal("200")
