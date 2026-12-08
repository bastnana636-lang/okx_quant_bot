import binascii
import hashlib
import hmac
import json
import os
from abc import ABC, abstractmethod

from Crypto.Hash import keccak
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from pydantic import SecretStr

from hummingbot.client.settings import CONF_DIR_PATH

PASSWORD_VERIFICATION_WORD = "HummingBot"
PASSWORD_VERIFICATION_PATH = CONF_DIR_PATH / ".password_verification"

DKLEN = 32
PBKDF2_DEFAULT_WORK_FACTOR = 1000000
SCRYPT_DEFAULT_WORK_FACTOR = 262144
SCRYPT_R = 8
SCRYPT_P = 1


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


class BaseSecretsManager(ABC):
    def __init__(self, password: str):
        self._password = password

    @property
    def password(self) -> SecretStr:
        return SecretStr(self._password)

    @abstractmethod
    def encrypt_secret_value(self, attr: str, value: str):
        pass

    @abstractmethod
    def decrypt_secret_value(self, attr: str, value: str) -> str:
        pass


class ETHKeyFileSecretManger(BaseSecretsManager):
    def encrypt_secret_value(self, attr: str, value: str):
        if self._password is None:
            raise ValueError(f"Could not encrypt secret attribute {attr} because no password was provided.")
        password_bytes = self._password.encode()
        value_bytes = value.encode()
        keyfile_json = _create_v3_keyfile_json(value_bytes, password_bytes)
        json_str = json.dumps(keyfile_json)
        encrypted_value = binascii.hexlify(json_str.encode()).decode()
        return encrypted_value

    def decrypt_secret_value(self, attr: str, value: str) -> str:
        if self._password is None:
            raise ValueError(f"Could not decrypt secret attribute {attr} because no password was provided.")
        raw_bytes = binascii.unhexlify(value)
        keyfile_json = json.loads(raw_bytes.decode())
        decrypted_bytes = _decrypt_v3_keyfile_json(keyfile_json, self._password.encode())
        return decrypted_bytes.decode()


def store_password_verification(secrets_manager: BaseSecretsManager):
    encrypted_word = secrets_manager.encrypt_secret_value(PASSWORD_VERIFICATION_WORD, PASSWORD_VERIFICATION_WORD)
    with open(PASSWORD_VERIFICATION_PATH, "w") as f:
        f.write(encrypted_word)


def validate_password(secrets_manager: BaseSecretsManager) -> bool:
    valid = False
    with open(PASSWORD_VERIFICATION_PATH, "r") as f:
        encrypted_word = f.read()
    try:
        decrypted_word = secrets_manager.decrypt_secret_value(PASSWORD_VERIFICATION_WORD, encrypted_word)
        valid = decrypted_word == PASSWORD_VERIFICATION_WORD
    except ValueError as e:
        if str(e) != "MAC mismatch":
            raise e
    return valid


def _create_v3_keyfile_json(message_to_encrypt, password, kdf="pbkdf2", work_factor=None):
    """
    Encrypt message by a given password in Ethereum V3 keyfile JSON format.
    """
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
        raise NotImplementedError("KDF not implemented: {0}".format(kdf))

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
