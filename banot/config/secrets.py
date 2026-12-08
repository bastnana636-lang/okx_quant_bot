"""Local keystore encryption compatible with existing conf/.password_verification & okx_perpetual.yml.

Directly lifted from Hummingbot's pure-Python ETHKeyFileSecretManger so existing encrypted
OKX credentials continue to work without re-entering API keys.
"""

from __future__ import annotations

import binascii
import hashlib
import hmac
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml
from Crypto.Hash import keccak
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from pydantic import SecretStr

from banot import conf_path

PASSWORD_VERIFICATION_WORD = "HummingBot"

DKLEN = 32
PBKDF2_DEFAULT_WORK_FACTOR = 1000000
SCRYPT_DEFAULT_WORK_FACTOR = 262144
SCRYPT_R = 8
SCRYPT_P = 1


def password_verification_path(conf_dir: Optional[Path] = None) -> Path:
    return (conf_dir or conf_path()) / ".password_verification"


def okx_connector_config_path(conf_dir: Optional[Path] = None) -> Path:
    return (conf_dir or conf_path()) / "connectors" / "okx_perpetual.yml"


def _keccak256(data: bytes) -> bytes:
    return keccak.new(digest_bits=256, data=data).digest()


def _derive_key(password_bytes: bytes, kdf: str, kdfparams: dict) -> bytes:
    salt = binascii.unhexlify(kdfparams["salt"])
    dklen = int(kdfparams.get("dklen", DKLEN))
    if kdf == "pbkdf2":
        prf = kdfparams.get("prf", "hmac-sha256")
        if prf != "hmac-sha256":
            raise NotImplementedError(f"PBKDF2 PRF not implemented: {prf}")
        return hashlib.pbkdf2_hmac("sha256", password_bytes, salt, int(kdfparams["c"]), dklen=dklen)
    if kdf == "scrypt":
        return hashlib.scrypt(
            password_bytes,
            salt=salt,
            n=int(kdfparams["n"]),
            r=int(kdfparams["r"]),
            p=int(kdfparams["p"]),
            maxmem=1024 * 1024 * 1024,
            dklen=dklen,
        )
    raise NotImplementedError(f"KDF not implemented: {kdf}")


def _aes_ctr_transform(key: bytes, iv_bytes: bytes, data: bytes) -> bytes:
    if len(iv_bytes) < 16:
        iv_bytes = iv_bytes.rjust(16, b"\x00")
    cipher = Cipher(algorithms.AES(key), modes.CTR(iv_bytes))
    encryptor = cipher.encryptor()
    return encryptor.update(data) + encryptor.finalize()


def _decrypt_v3_keyfile_json(keyfile_json: dict, password_bytes: bytes) -> bytes:
    crypto = keyfile_json.get("crypto") or keyfile_json.get("Crypto")
    if crypto is None:
        raise ValueError("Invalid keyfile JSON: missing crypto section")
    cipher_name = crypto.get("cipher")
    if cipher_name != "aes-128-ctr":
        raise NotImplementedError(f"Cipher not implemented: {cipher_name}")

    kdf = crypto["kdf"]
    kdfparams = crypto["kdfparams"]
    derived_key = _derive_key(password_bytes, kdf, kdfparams)

    ciphertext = binascii.unhexlify(crypto["ciphertext"])
    expected_mac = binascii.unhexlify(crypto["mac"])
    actual_mac = _keccak256(derived_key[16:32] + ciphertext)
    if not hmac.compare_digest(actual_mac, expected_mac):
        raise ValueError("MAC mismatch")

    iv_hex = crypto["cipherparams"]["iv"]
    if len(iv_hex) % 2:
        iv_hex = "0" + iv_hex
    iv_bytes = binascii.unhexlify(iv_hex)
    return _aes_ctr_transform(derived_key[:16], iv_bytes, ciphertext)


def _create_v3_keyfile_json(
    message_to_encrypt: bytes,
    password: bytes,
    kdf: str = "pbkdf2",
    work_factor: Optional[int] = None,
) -> dict:
    """Encrypt message by a given password in Ethereum V3 keyfile JSON format."""
    salt = os.urandom(16)

    if work_factor is None:
        work_factor = PBKDF2_DEFAULT_WORK_FACTOR if kdf == "pbkdf2" else SCRYPT_DEFAULT_WORK_FACTOR

    if kdf == "pbkdf2":
        kdfparams = {
            "c": work_factor,
            "dklen": DKLEN,
            "prf": "hmac-sha256",
            "salt": binascii.hexlify(salt).decode(),
        }
    elif kdf == "scrypt":
        kdfparams = {
            "dklen": DKLEN,
            "n": work_factor,
            "r": SCRYPT_R,
            "p": SCRYPT_P,
            "salt": binascii.hexlify(salt).decode(),
        }
    else:
        raise NotImplementedError(f"KDF not implemented: {kdf}")

    derived_key = _derive_key(password, kdf, kdfparams)
    iv_bytes = os.urandom(16)
    encrypt_key = derived_key[:16]
    ciphertext = _aes_ctr_transform(encrypt_key, iv_bytes, message_to_encrypt)
    mac = _keccak256(derived_key[16:32] + ciphertext)

    return {
        "crypto": {
            "cipher": "aes-128-ctr",
            "cipherparams": {
                "iv": binascii.hexlify(iv_bytes).decode(),
            },
            "ciphertext": binascii.hexlify(ciphertext).decode(),
            "kdf": kdf,
            "kdfparams": kdfparams,
            "mac": binascii.hexlify(mac).decode(),
        },
        "version": 3,
        "alias": "",
    }


class BaseSecretsManager(ABC):
    def __init__(self, password: str):
        self._password = password

    @property
    def password(self) -> SecretStr:
        return SecretStr(self._password)

    @abstractmethod
    def encrypt_secret_value(self, attr: str, value: str) -> str:
        pass

    @abstractmethod
    def decrypt_secret_value(self, attr: str, value: str) -> str:
        pass


class ETHKeyFileSecretManger(BaseSecretsManager):
    """Retains exact class name & format for 100% backward compatibility with existing keystores."""

    def encrypt_secret_value(self, attr: str, value: str) -> str:
        if self._password is None:
            raise ValueError(f"Could not encrypt secret attribute {attr} because no password was provided.")
        keyfile_json = _create_v3_keyfile_json(value.encode(), self._password.encode())
        return binascii.hexlify(json.dumps(keyfile_json).encode()).decode()

    def decrypt_secret_value(self, attr: str, value: str) -> str:
        if self._password is None:
            raise ValueError(f"Could not decrypt secret attribute {attr} because no password was provided.")
        keyfile_json = json.loads(binascii.unhexlify(value).decode())
        return _decrypt_v3_keyfile_json(keyfile_json, self._password.encode()).decode()


def store_password_verification(secrets_manager: BaseSecretsManager, conf_dir: Optional[Path] = None) -> Path:
    path = password_verification_path(conf_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    encrypted_word = secrets_manager.encrypt_secret_value(PASSWORD_VERIFICATION_WORD, PASSWORD_VERIFICATION_WORD)
    path.write_text(encrypted_word, encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def validate_password(secrets_manager: BaseSecretsManager, conf_dir: Optional[Path] = None) -> bool:
    path = password_verification_path(conf_dir)
    if not path.is_file():
        return False
    encrypted_word = path.read_text(encoding="utf-8").strip()
    try:
        decrypted_word = secrets_manager.decrypt_secret_value(PASSWORD_VERIFICATION_WORD, encrypted_word)
        return decrypted_word == PASSWORD_VERIFICATION_WORD
    except (ValueError, binascii.Error, json.JSONDecodeError) as exc:
        if str(exc) == "MAC mismatch":
            return False
        raise


@dataclass(frozen=True)
class OKXCredentials:
    api_key: str
    secret_key: str
    passphrase: str


def save_okx_credentials(
    password: str,
    api_key: str,
    secret_key: str,
    passphrase: str,
    conf_dir: Optional[Path] = None,
) -> Path:
    """Encrypt and persist OKX API credentials in conf/connectors/okx_perpetual.yml."""
    secrets = ETHKeyFileSecretManger(password)
    pv_path = password_verification_path(conf_dir)
    if not pv_path.is_file():
        store_password_verification(secrets, conf_dir=conf_dir)
    elif not validate_password(secrets, conf_dir=conf_dir):
        raise ValueError("Invalid keystore password")

    payload = {
        "connector": "okx_perpetual",
        "okx_perpetual_api_key": secrets.encrypt_secret_value("okx_perpetual_api_key", api_key),
        "okx_perpetual_secret_key": secrets.encrypt_secret_value("okx_perpetual_secret_key", secret_key),
        "okx_perpetual_passphrase": secrets.encrypt_secret_value("okx_perpetual_passphrase", passphrase),
    }
    target = okx_connector_config_path(conf_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def load_okx_credentials(password: str, conf_dir: Optional[Path] = None) -> OKXCredentials:
    """Decrypt OKX API credentials from conf/connectors/okx_perpetual.yml."""
    secrets = ETHKeyFileSecretManger(password)
    pv_path = password_verification_path(conf_dir)
    if pv_path.is_file() and not validate_password(secrets, conf_dir=conf_dir):
        raise ValueError("Invalid keystore password")

    target = okx_connector_config_path(conf_dir)
    if not target.is_file():
        raise FileNotFoundError(f"Encrypted OKX connector config not found: {target}")

    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    required = ("okx_perpetual_api_key", "okx_perpetual_secret_key", "okx_perpetual_passphrase")
    decrypted = {}
    for field in required:
        enc = raw.get(field)
        if not enc:
            raise ValueError(f"Missing encrypted credential field: {field}")
        decrypted[field] = secrets.decrypt_secret_value(field, str(enc))

    return OKXCredentials(
        api_key=decrypted["okx_perpetual_api_key"],
        secret_key=decrypted["okx_perpetual_secret_key"],
        passphrase=decrypted["okx_perpetual_passphrase"],
    )
